"""Cost, lifecycle and idle-shutdown checks; every AWS/network call is mocked."""

import ast
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import shlex
import tempfile
import types
import unittest
from unittest.mock import patch

MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "aws_glm53.py"
MODULE_SPEC = importlib.util.spec_from_file_location("aws_glm53", MODULE_PATH)
deployment = importlib.util.module_from_spec(MODULE_SPEC)
MODULE_SPEC.loader.exec_module(deployment)


class DeploymentTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.args = types.SimpleNamespace(
            region="us-east-1", profile=None, state=self.directory / "state.json",
            max_hourly=5.0, minutes=60, idle_minutes=10, local_port=8080,
        )
        guards = [
            patch.object(deployment, "aws", side_effect=AssertionError("Unexpected AWS call")),
            patch("urllib.request.urlopen", side_effect=AssertionError("Unexpected network call")),
        ]
        for guard in guards:
            guard.start()
            self.addCleanup(guard.stop)

    def state(self):
        return {
            "owner": deployment.OWNER, "run_id": "run1", "name": "glm53-test-run1",
            "region": "us-east-1", "account": "123", "cleaned": False,
            "key_name": "glm53-test-run1",
        }

    def tagged(self, **values):
        return dict(Tags=[
            {"Key": "ManagedBy", "Value": deployment.OWNER},
            {"Key": "RunId", "Value": "run1"},
        ], **values)

    def test_tunnel_keeps_ssh_alive_without_running_remote_command(self):
        state = dict(self.state(), key_path=str(self.directory / "key.pem"))
        instance = {"PublicIpAddress": "192.0.2.1"}
        argv = ["aws_glm53.py", "tunnel", "--state", str(self.args.state), "--local-port", "18080"]
        with patch.object(deployment.sys, "argv", argv), \
             patch.object(deployment.shutil, "which", return_value="/usr/local/bin/aws"), \
             patch.object(deployment, "load", return_value=state), \
             patch.object(deployment, "discover_instance", return_value=instance), \
             patch.object(deployment.subprocess, "call", return_value=0) as ssh, \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(deployment.main(), 0)

        ssh.assert_called_once()
        command = ssh.call_args.args[0]
        options = dict(command[index + 1].split("=", 1)
                       for index, token in enumerate(command) if token == "-o")
        self.assertEqual(options["ServerAliveInterval"], "30")
        self.assertEqual(options["ServerAliveCountMax"], "3")
        self.assertEqual(options["ExitOnForwardFailure"], "yes")
        self.assertIn("-NT", command)
        self.assertEqual(command[command.index("-L") + 1], "127.0.0.1:18080:127.0.0.1:8080")
        self.assertEqual(command[-1], "ubuntu@192.0.2.1")

    def test_refresh_ssh_ingress_replaces_only_owned_single_ip_rule(self):
        state = dict(self.state(), security_group_id="sg-owned")
        rule = {"IpProtocol": "tcp", "FromPort": 22, "ToPort": 22,
                "IpRanges": [{"CidrIp": "8.8.8.8/32"}]}
        group = self.tagged(GroupId="sg-owned", GroupName=state["name"], IpPermissions=[rule])
        mutations = []

        def fake_aws(args, service, operation, *options):
            if operation == "describe-security-groups":
                return {"SecurityGroups": [group]}
            mutations.append((operation, options[-1]))
            if operation == "revoke-security-group-ingress":
                group["IpPermissions"] = []
            if operation == "authorize-security-group-ingress":
                group["IpPermissions"] = [dict(rule, IpRanges=[{"CidrIp": options[-1]}])]
            return {}

        with patch.object(deployment, "aws", fake_aws), patch.object(deployment, "caller_ipv4", return_value="9.9.9.9"):
            self.assertTrue(deployment.refresh_ssh_ingress(self.args, state))
            self.assertFalse(deployment.refresh_ssh_ingress(self.args, state))
        self.assertEqual(mutations, [
            ("revoke-security-group-ingress", "8.8.8.8/32"),
            ("authorize-security-group-ingress", "9.9.9.9/32"),
        ])

    def test_refresh_ssh_ingress_refuses_unowned_or_broad_rules(self):
        state = dict(self.state(), security_group_id="sg-owned")
        group = self.tagged(GroupId="sg-owned", GroupName=state["name"], IpPermissions=[{
            "IpProtocol": "tcp", "FromPort": 22, "ToPort": 22,
            "IpRanges": [{"CidrIp": "0.0.0.0/0"}],
        }])
        with patch.object(deployment, "aws", return_value={"SecurityGroups": [group]}) as aws:
            with self.assertRaisesRegex(deployment.CommandError, "CIDR"):
                deployment.refresh_ssh_ingress(self.args, state)
            group["IpPermissions"] = []
            group["Tags"] = []
            with self.assertRaisesRegex(deployment.CommandError, "ownership"):
                deployment.refresh_ssh_ingress(self.args, state)
        self.assertTrue(all(call.args[2] == "describe-security-groups" for call in aws.call_args_list))

    def run_boot_pipeline(self, failure="none"):
        """Run the generated concurrency/wait logic with local shell command fakes."""
        source = deployment.user_data(60)
        start = source.index("mkdir -p /opt/glm53/models")
        finish = source.index("chown -R ubuntu:ubuntu /opt/glm53", start)
        pipeline = source[start:finish].replace("/opt/glm53", str(self.directory / "remote"))
        trap = next(line for line in source.splitlines() if line.startswith("trap "))
        trap = trap.replace("/usr/sbin/shutdown", "shutdown")
        trap = trap.replace("/dev/console", shlex.quote(str(self.directory / "console")))
        fixture = r'''
work=WORK_DIRECTORY
failure=FAILURE_MODE
events="$work/events"
wait_for() {
    for attempt in {1..100}; do
        if [[ -f "$1" ]]; then return 0; fi
        sleep 0.01
    done
    return 73
}
shutdown() { echo shutdown >> "$events"; }
git() {
    if [[ "$*" == *"rev-parse HEAD" ]]; then echo LLAMA_COMMIT; fi
    return 0
}
cmake() {
    if [[ "$1" == --build ]]; then
        echo build-start >> "$events"
        touch "$work/build-started"
        wait_for "$work/download-started"
        if [[ "$failure" == build ]]; then return 2; fi
        echo build-finish >> "$events"
    fi
}
curl() {
    local output=""
    while (( $# )); do
        if [[ "$1" == --output ]]; then output="$2"; shift 2; else shift; fi
    done
    echo download-start >> "$events"
    touch "$work/download-started"
    wait_for "$work/build-started"
    if [[ "$failure" == download ]]; then return 22; fi
    sleep 0.05
    printf stub > "$output"
    echo download-finish >> "$events"
}
stat() {
    if [[ "$failure" == size ]]; then echo 1; return; fi
    case "$3" in
        *00001-of-00002*) echo FIRST_SIZE ;;
        *00002-of-00002*) echo SECOND_SIZE ;;
        *) return 1 ;;
    esac
}
'''.replace("WORK_DIRECTORY", shlex.quote(str(self.directory))).replace(
            "FAILURE_MODE", shlex.quote(failure)).replace("LLAMA_COMMIT", deployment.LLAMA_COMMIT).replace(
            "FIRST_SIZE", str(next(iter(deployment.SHARDS.values())))).replace(
            "SECOND_SIZE", str(list(deployment.SHARDS.values())[1]))
        # Only this bounded pipeline executes; no apt/systemctl/SSH/AWS commands run.
        script = "set -Eeuo pipefail\n" + fixture + "\n" + trap + "\n" + pipeline
        script += 'echo service-start >> "$events"\n'
        result = deployment.subprocess.run(["/bin/bash"], input=script, text=True,
                                           capture_output=True, timeout=5)
        events = (self.directory / "events").read_text().splitlines()
        return result, events

    def test_boot_overlaps_download_and_build_then_waits_before_service(self):
        source = deployment.user_data(60)
        self.assertEqual(deployment.INSTANCE_TYPE, "g7e.2xlarge")
        self.assertEqual(deployment.VCPUS, 8)
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=120", source)
        self.assertIn("-DLLAMA_USE_PREBUILT_UI=OFF", source)
        self.assertIn("nvidia-smi --query-gpu=name,memory.total", source)
        self.assertIn("--gpu-layers all", source)
        self.assertNotIn("--tensor-split", source)
        self.assertLess(source.index("systemctl enable --now glm53-expiry.timer"),
                        source.index("apt-get install"))
        self.assertLess(source.index("apt-get install"), source.index("download_pid=$!"))
        result, events = self.run_boot_pipeline()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(events.count("download-finish"), 2)
        self.assertLess(events.index("build-start"), events.index("download-finish"))
        self.assertEqual(events[-1], "service-start")
        self.assertNotIn("shutdown", events)

    def test_boot_download_failure_shuts_down_without_starting_service(self):
        result, events = self.run_boot_pipeline("download")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("shutdown", events)
        self.assertNotIn("service-start", events)

    def test_boot_build_failure_shuts_down_without_starting_service(self):
        result, events = self.run_boot_pipeline("build")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("shutdown", events)
        self.assertNotIn("service-start", events)

    def test_boot_shard_size_failure_shuts_down_without_starting_service(self):
        result, events = self.run_boot_pipeline("size")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("shutdown", events)
        self.assertNotIn("service-start", events)

    def test_zero_quota_blocks_start_before_price_or_mutation(self):
        calls = []

        def fake_aws(args, service, operation, *options):
            calls.append((service, operation))
            if service == "sts":
                return {"Account": "123"}
            if service == "service-quotas":
                return {"Quota": {"Value": 0}}
            self.fail("Unexpected AWS operation: " + operation)

        with patch.object(deployment, "aws", fake_aws):
            with self.assertRaisesRegex(deployment.CommandError, "quota is below"):
                deployment.start(self.args)
        self.assertEqual(calls, [("sts", "get-caller-identity"), ("service-quotas", "get-service-quota")])
        self.assertFalse(self.args.state.exists())

    def test_g7e_quota_boundary_is_checked_before_price(self):
        def fake_aws(args, service, operation, *options):
            if service == "sts":
                return {"Account": "123"}
            if service == "service-quotas":
                return {"Quota": {"Value": 7}}
            self.fail("Unexpected AWS operation: " + operation)

        with patch.object(deployment, "aws", fake_aws), \
             patch.object(deployment, "instance_price", side_effect=AssertionError("Price queried too soon")):
            with self.assertRaisesRegex(deployment.CommandError, "below 8 vCPUs"):
                deployment.plan(self.args, require_quota=True)

        with patch.object(deployment, "aws", side_effect=lambda args, service, operation, *options:
                          {"Account": "123"} if service == "sts" else {"Quota": {"Value": 8}}), \
             patch.object(deployment, "instance_price", return_value=3.36312), \
             patch.object(deployment, "resolve_ami", return_value={
                 "ImageId": "ami-test", "Name": "Ubuntu 24.04 GPU", "RootDeviceName": "/dev/sda1",
             }), patch.object(deployment, "network", return_value=("vpc-test", {
                 "SubnetId": "subnet-test", "AvailabilityZone": "us-east-1d",
             })), contextlib.redirect_stdout(io.StringIO()):
            report = deployment.plan(self.args, require_quota=True)
        self.assertEqual(report["required_vcpus"], 8)
        self.assertLess(report["estimated_total_usd_per_hour"], self.args.max_hourly)

    def test_overbudget_start_includes_overheads_and_creates_nothing(self):
        calls = []

        def fake_aws(args, service, operation, *options):
            calls.append(operation)
            if service == "sts":
                return {"Account": "123"}
            if service == "service-quotas":
                return {"Quota": {"Value": 48}}
            self.fail("Unexpected AWS operation: " + operation)

        # Compute alone equals the cap; storage and IPv4 make this unaffordable.
        with patch.object(deployment, "aws", fake_aws), patch.object(deployment, "instance_price", return_value=5):
            with self.assertRaisesRegex(deployment.CommandError, "exceeds"):
                deployment.start(self.args)
        self.assertEqual(calls, ["get-caller-identity", "get-service-quota"])
        self.assertFalse(self.args.state.exists())

    def test_price_is_extracted_from_ondemand_hourly_dimension(self):
        product = {"terms": {"OnDemand": {"offer": {"priceDimensions": {
            "hourly": {"unit": "Hrs", "beginRange": "0", "pricePerUnit": {"USD": "4.6016"}},
        }}}}}
        with patch.object(deployment, "aws", return_value={"PriceList": [json.dumps(product)]}):
            self.assertEqual(deployment.instance_price(self.args), 4.6016)

    def test_missing_price_fails_closed(self):
        with patch.object(deployment, "aws", return_value={"PriceList": []}):
            with self.assertRaisesRegex(deployment.CommandError, "unambiguous"):
                deployment.instance_price(self.args)

    def network_fixture(self, private_zone=None):
        """Two offered zones with existing subnets; optionally make one private."""
        calls = []

        def fake_aws(args, service, operation, *options):
            calls.append(operation)
            if operation == "describe-vpcs":
                return {"Vpcs": [{"VpcId": "vpc-existing"}]}
            if operation == "describe-subnets":
                return {"Subnets": [
                    {"SubnetId": "subnet-" + zone[-1], "AvailabilityZone": zone, "State": "available"}
                    for zone in ["us-east-1a", "us-east-1b"]
                ]}
            if operation == "describe-instance-type-offerings":
                return {"InstanceTypeOfferings": [{"Location": zone} for zone in ["us-east-1a", "us-east-1b"]]}
            if operation == "describe-route-tables":
                tables = [{"Associations": [{"Main": True}], "Routes": [{
                    "DestinationCidrBlock": "0.0.0.0/0", "GatewayId": "igw-existing", "State": "active",
                }]}]
                if private_zone:
                    tables.append({"Associations": [{"SubnetId": "subnet-" + private_zone[-1]}], "Routes": []})
                return {"RouteTables": tables}
            self.fail("Unexpected AWS operation: " + operation)

        return fake_aws, calls

    def test_requested_zone_selects_its_public_subnet(self):
        self.args.availability_zone = "us-east-1b"
        fake_aws, calls = self.network_fixture()
        with patch.object(deployment, "aws", fake_aws):
            vpc, subnet = deployment.network(self.args)
        self.assertEqual(vpc, "vpc-existing")
        self.assertEqual(subnet["SubnetId"], "subnet-b")
        self.assertTrue(all(operation.startswith("describe-") for operation in calls))

    def test_unoffered_requested_zone_is_rejected_without_mutation(self):
        self.args.availability_zone = "us-east-1c"
        fake_aws, calls = self.network_fixture()
        with patch.object(deployment, "aws", fake_aws):
            with self.assertRaisesRegex(deployment.CommandError, "not offered.*us-east-1c"):
                deployment.network(self.args)
        self.assertNotIn("describe-route-tables", calls)
        self.assertTrue(all(operation.startswith("describe-") for operation in calls))

    def test_requested_zone_with_private_subnet_does_not_fall_back_to_another_zone(self):
        self.args.availability_zone = "us-east-1b"
        fake_aws, calls = self.network_fixture(private_zone="us-east-1b")
        with patch.object(deployment, "aws", fake_aws):
            with self.assertRaisesRegex(deployment.CommandError, "No existing public subnet in us-east-1b"):
                deployment.network(self.args)
        self.assertTrue(all(operation.startswith("describe-") for operation in calls))

    def test_omitted_zone_preserves_default_subnet_selection(self):
        fake_aws, _ = self.network_fixture()
        with patch.object(deployment, "aws", fake_aws):
            _, subnet = deployment.network(self.args)
        self.assertEqual(subnet["AvailabilityZone"], "us-east-1a")

    def test_lost_launch_response_triggers_tag_discovery_and_termination(self):
        run_id = "a" * 32
        calls = []
        launch_spec = {}
        report = {
            "account": "123", "vpc_id": "vpc-test", "ami_id": "ami-test",
            "subnet_id": "subnet-test", "root_device": "/dev/sda1",
        }
        instance = {
            "InstanceId": "i-created", "State": {"Name": "pending"},
            "Tags": [{"Key": "ManagedBy", "Value": deployment.OWNER}, {"Key": "RunId", "Value": run_id}],
        }

        def fake_aws(args, service, operation, *options):
            calls.append((operation, options))
            if operation in {"import-key-pair", "authorize-security-group-ingress", "terminate-instances"}:
                return {}
            if operation == "create-security-group":
                return {"GroupId": "sg-created"}
            if operation == "run-instances":
                launch_spec.update(json.loads(options[options.index("--cli-input-json") + 1]))
                raise deployment.CommandError("Response lost after AWS accepted the launch")
            if operation == "get-caller-identity":
                return {"Account": "123"}
            if operation == "describe-instances":
                self.assertIn("Name=tag:RunId,Values=" + run_id, options)
                return {"Reservations": [{"Instances": [instance]}]}
            self.fail("Unexpected AWS operation: " + operation)

        def fake_keygen(command, **kwargs):
            self.assertEqual(command[0], "ssh-keygen")
            key_path = Path(command[-1])
            key_path.write_text("dummy test key")
            Path(str(key_path) + ".pub").write_text("dummy test public key")

        with patch.object(deployment, "plan", return_value=report), patch.object(deployment, "aws", fake_aws), \
             patch.object(deployment.uuid, "uuid4", return_value=types.SimpleNamespace(hex=run_id)), \
             patch("urllib.request.urlopen", return_value=io.BytesIO(b"8.8.8.8\n")), \
             patch.object(deployment.subprocess, "run", side_effect=fake_keygen), \
             contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaisesRegex(deployment.CommandError, "Response lost"):
                deployment.start(self.args)

        persisted = json.loads(self.args.state.read_text())
        self.assertNotIn("instance_id", persisted)
        self.assertEqual(persisted["run_id"], run_id)
        self.assertEqual(launch_spec["ClientToken"], run_id)
        self.assertEqual(launch_spec["InstanceInitiatedShutdownBehavior"], "terminate")
        self.assertTrue(launch_spec["BlockDeviceMappings"][0]["Ebs"]["DeleteOnTermination"])
        self.assertEqual([op for op, _ in calls].count("terminate-instances"), 1)
        self.assertNotIn("delete-security-group", [op for op, _ in calls])

    def test_lost_group_response_is_recovered_and_cleanup_is_idempotent(self):
        state = self.state()  # Group creation succeeded without a saved GroupId.
        remaining = {"group": True, "key": True}
        calls = []

        def fake_aws(args, service, operation, *options):
            calls.append(operation)
            if operation == "describe-instances":
                return {"Reservations": []}
            if operation == "describe-security-groups":
                groups = [self.tagged(GroupId="sg-created", GroupName=state["name"])] if remaining["group"] else []
                return {"SecurityGroups": groups}
            if operation == "delete-security-group":
                remaining["group"] = False
                return {}
            if operation == "describe-key-pairs":
                return {"KeyPairs": [self.tagged(KeyName=state["name"])] if remaining["key"] else []}
            if operation == "delete-key-pair":
                remaining["key"] = False
                return {}
            if operation == "describe-volumes":
                return {"Volumes": []}
            self.fail("Unexpected AWS operation: " + operation)

        with patch.object(deployment, "load", return_value=state), patch.object(deployment, "aws", fake_aws), \
             contextlib.redirect_stdout(io.StringIO()):
            deployment.cleanup(self.args)
            deployment.cleanup(self.args)
        self.assertTrue(state["cleaned"])
        self.assertEqual(calls.count("delete-security-group"), 1)
        self.assertEqual(calls.count("delete-key-pair"), 1)

    def test_changed_instance_tags_prevent_termination(self):
        state = self.state()
        state["instance_id"] = "i-known"
        calls = []

        def fake_aws(args, service, operation, *options):
            calls.append(operation)
            if "Name=instance-id,Values=i-known" in options:
                return {"Reservations": [{"Instances": [{
                    "InstanceId": "i-known", "State": {"Name": "running"}, "Tags": [],
                }]}]}
            return {"Reservations": []}

        with patch.object(deployment, "aws", fake_aws):
            with self.assertRaisesRegex(deployment.CommandError, "ownership tags"):
                deployment.terminate(self.args, state)
        self.assertNotIn("terminate-instances", calls)

    def test_changed_group_tags_prevent_deletion(self):
        state = self.state()
        state["security_group_id"] = "sg-known"
        calls = []

        def fake_aws(args, service, operation, *options):
            calls.append(operation)
            if operation == "describe-instances":
                return {"Reservations": []}
            if operation == "describe-security-groups":
                if "Name=group-id,Values=sg-known" in options:
                    return {"SecurityGroups": [{"GroupId": "sg-known", "GroupName": state["name"], "Tags": []}]}
                return {"SecurityGroups": []}
            self.fail("Unexpected AWS operation: " + operation)

        with patch.object(deployment, "load", return_value=state), patch.object(deployment, "aws", fake_aws):
            with self.assertRaisesRegex(deployment.CommandError, "ownership/name"):
                deployment.cleanup(self.args)
        self.assertNotIn("delete-security-group", calls)

    def test_different_aws_account_blocks_all_cleanup_mutations(self):
        self.args.state.write_text(json.dumps(self.state()))
        with patch.object(deployment, "aws", return_value={"Account": "different"}) as aws:
            with self.assertRaisesRegex(deployment.CommandError, "account differs"):
                deployment.cleanup(self.args)
        self.assertEqual(aws.call_count, 1)
        self.assertEqual(aws.call_args.args[1:3], ("sts", "get-caller-identity"))

    def test_ami_extra_ebs_is_rejected_before_launch(self):
        image = {
            "ImageId": "ami-test", "Architecture": "x86_64", "State": "available",
            "Name": "Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04) 20261006",
            "RootDeviceName": "/dev/sda1",
            "BlockDeviceMappings": [{"DeviceName": "/dev/sda1", "Ebs": {"VolumeSize": 100}}],
        }

        def fake_aws(args, service, operation, *options):
            return {"Parameter": {"Value": "ami-test"}} if service == "ssm" else {"Images": [image]}

        with patch.object(deployment, "aws", fake_aws):
            self.assertEqual(deployment.resolve_ami(self.args)["ImageId"], "ami-test")
            image["BlockDeviceMappings"].append({"DeviceName": "/dev/sdf", "Ebs": {"VolumeSize": 100}})
            with self.assertRaisesRegex(deployment.CommandError, "additional EBS"):
                deployment.resolve_ami(self.args)

    def test_idle_watchdog_waits_for_ready_tracks_activity_then_shuts_down(self):
        snapshots = [
            [],  # Model is not ready: do not start the idle clock.
            [{"id": 0, "id_task": None, "is_processing": False}],
            [{"id": 0, "id_task": 1, "is_processing": True}],
            [{"id": 0, "id_task": 1, "is_processing": False}],
            [{"id": 0, "id_task": 2, "is_processing": False}],  # Completed between polls.
            [{"id": 0, "id_task": 2, "is_processing": False}],
        ]
        responses = [io.BytesIO(json.dumps(snapshot).encode()) for snapshot in snapshots]

        class PollLimitExceeded(BaseException):
            """An incorrect watchdog must fail this test instead of polling forever."""

        source = deployment.idle_watchdog(10)
        ast.parse(source)
        with patch("urllib.request.urlopen", side_effect=responses), \
             patch("time.monotonic", side_effect=[0, 700, 1000, 1400, 2001]) as clock, \
             patch("time.sleep", side_effect=[None] * 5 + [PollLimitExceeded()]), \
             patch("subprocess.run") as shutdown, contextlib.redirect_stdout(io.StringIO()):
            exec(compile(source, "<idle-watchdog>", "exec"), {})
        self.assertEqual(clock.call_count, 5)
        shutdown.assert_called_once_with(["/usr/sbin/shutdown", "-h", "now"], check=True)


if __name__ == "__main__":
    unittest.main()
