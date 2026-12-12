"""Lifecycle bridge tests: no AWS, SSH, Docker, or inference traffic is allowed."""

import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch


SPEC = importlib.util.spec_from_file_location("router_desk_aws", Path(__file__).resolve().parents[1] / "scripts/router_desk_aws.py")
bridge = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bridge)


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.path = self.directory / "state.json"
        self.controller = bridge.Controller(self.directory, self.path, monitor=False, acquire_lock=False)
        self.addCleanup(self.controller.close)
        self.instances = []
        self.volumes = []
        self.groups = []
        self.keys = []
        self.calls = []
        self.mutations = []
        self.guards = [
            patch.object(bridge.deployment, "aws", side_effect=self.aws),
            patch.object(bridge.subprocess, "run", side_effect=AssertionError("Unexpected subprocess")),
            patch.object(bridge.subprocess, "Popen", side_effect=AssertionError("Unexpected process")),
            patch.object(bridge.request, "build_opener", side_effect=AssertionError("Unexpected HTTP")),
        ]
        for guard in self.guards:
            guard.start()
            self.addCleanup(guard.stop)

    def state(self, cleaned=False):
        state = {
            "owner": bridge.deployment.OWNER, "run_id": "a" * 32,
            "region": bridge.deployment.REGION, "account": "123",
            "name": "glm53-test-aaaaaaaaaa", "created_epoch": time.time() - 60,
            "cleaned": cleaned, "key_name": "glm53-test-aaaaaaaaaa",
            "key_path": str(self.directory / "glm53-test-aaaaaaaaaa.pem"),
            "instance_id": "i-test", "plan": {"availability_zone": "us-east-1d", "estimated_total_usd_per_hour": 4.62413},
        }
        bridge.deployment.save(self.path, state)
        return state

    def instance(self, status="running", run_id="a" * 32):
        return {
            "InstanceId": "i-test", "State": {"Name": status},
            "PublicIpAddress": "192.0.2.20", "LaunchTime": bridge._iso(time.time() - 60),
            "Placement": {"AvailabilityZone": "us-east-1d"},
            "Tags": [{"Key": "ManagedBy", "Value": bridge.deployment.OWNER}, {"Key": "RunId", "Value": run_id}],
        }

    def aws(self, args, service, operation, *options):
        self.calls.append((service, operation, options))
        if operation == "get-caller-identity":
            return {"Account": "123"}
        if operation == "describe-instances":
            values = self.instances
            run_filter = next((str(option).split("Values=", 1)[1] for option in options
                               if str(option).startswith("Name=tag:RunId,")), None)
            if run_filter:
                values = [item for item in values if any(tag.get("Key") == "RunId" and tag.get("Value") == run_filter
                                                         for tag in item.get("Tags", []))]
            if any(str(option).startswith("Name=instance-state-name") for option in options):
                values = [item for item in values if item["State"]["Name"] in bridge.ACTIVE_STATES]
            return {"Reservations": [{"Instances": values}]}
        if operation == "describe-volumes":
            return {"Volumes": self.resource_values(self.volumes, options)}
        if operation == "describe-security-groups":
            return {"SecurityGroups": self.resource_values(self.groups, options)}
        if operation == "describe-key-pairs":
            return {"KeyPairs": self.resource_values(self.keys, options)}
        if operation == "terminate-instances":
            self.mutations.append((operation, options))
            return {}
        raise AssertionError("Unexpected AWS operation: " + operation)

    def resource_values(self, values, options):
        tagged = [dict(item, Tags=item.get("Tags", self.instance()["Tags"])) for item in values]
        run_filter = next((str(option).split("Values=", 1)[1] for option in options
                           if str(option).startswith("Name=tag:RunId,")), None)
        if run_filter:
            return [item for item in tagged if any(tag.get("Key") == "RunId" and tag.get("Value") == run_filter
                                                   for tag in item.get("Tags", []))]
        return tagged

    def test_cached_status_performs_no_cloud_or_process_work(self):
        status = self.controller.snapshot()
        self.assertEqual(status["phase"], "checking")
        self.assertEqual((status["maxHourly"], status["maxMinutes"], status["idleMinutes"]), (5, 60, 10))
        self.assertEqual(set(status), {"phase", "detail", "instanceId", "zone", "hourlyUsd", "expiresAt", "elapsedSeconds", "canStart", "canStop", "workspace", "maxHourly", "maxMinutes", "idleMinutes", "logs", "endpoint", "resourceUsage", "resourcesCheckedAt", "resourceSummary", "resourceScope", "lastResourceError", "isRefreshing"})
        self.assertEqual(status["resourceUsage"], "unknown")
        self.assertIsNone(status["resourcesCheckedAt"])
        self.assertEqual(self.calls, [])

    def test_cleaned_startup_checks_read_only_then_status_is_cached(self):
        self.state(cleaned=True)
        self.instances = [self.instance("terminated")]
        self.controller._reconcile()
        self.assertEqual(self.controller.snapshot()["phase"], "stopped")
        self.assertTrue(self.controller.snapshot()["canStart"])
        self.assertEqual(self.mutations, [])
        calls = len(self.calls)
        timestamp = self.controller.snapshot()["resourcesCheckedAt"]
        self.controller.status()
        self.assertEqual(len(self.calls), calls)
        self.assertEqual(self.controller.snapshot()["resourcesCheckedAt"], timestamp)

    def test_unrelated_active_glm_run_blocks_start(self):
        self.state(cleaned=True)
        self.instances = [self.instance(run_id="b" * 32)]
        with patch.object(bridge.deployment, "start") as launch:
            with self.assertRaisesRegex(bridge.ControllerError, "does not match"):
                self.controller._start_job()
        launch.assert_not_called()
        self.assertEqual(self.mutations, [])

    def test_late_visible_instance_after_clean_state_is_terminated(self):
        self.state(cleaned=True)
        self.controller._reconcile()
        self.assertEqual(self.controller.snapshot()["phase"], "stopped")
        # Simulate EC2's delayed visibility after a lost RunInstances response.
        self.instances = [self.instance("running")]
        self.controller._clean_checked_epoch = time.monotonic() - 31
        self.controller._reconcile()
        self.assertEqual(self.controller.snapshot()["phase"], "stopping")
        self.assertFalse(json.loads(self.path.read_text())["cleaned"])
        self.assertEqual([item[0] for item in self.mutations], ["terminate-instances"])

    def test_clean_marker_with_remaining_disk_blocks_new_launch(self):
        self.state(cleaned=True)
        self.volumes = [{"VolumeId": "vol-still-deleting", "State": "deleting"}]
        with patch.object(bridge.deployment, "cleanup") as cleanup, patch.object(bridge.deployment, "start") as launch:
            with self.assertRaisesRegex(bridge.ControllerError, "still has resources"):
                self.controller._start_job()
        cleanup.assert_called_once()
        launch.assert_not_called()

    def test_matching_existing_run_is_reconnected_without_launch(self):
        self.state()
        self.instances = [self.instance()]
        with patch.object(bridge.deployment, "start") as launch, patch.object(self.controller, "_reconcile") as reconcile:
            self.controller._start_job()
        launch.assert_not_called()
        reconcile.assert_called_once()
        self.assertEqual(self.controller.snapshot()["phase"], "booting")

    def test_repeated_start_clicks_share_one_inflight_job(self):
        entered, release = threading.Event(), threading.Event()

        def pending():
            entered.set()
            release.wait(2)

        with patch.object(self.controller, "_start_job", side_effect=pending) as launch:
            self.controller.start()
            self.assertTrue(entered.wait(1))
            self.controller.start()
            self.controller.start()
            release.set()
            self.controller._worker.join(2)
        self.assertEqual(launch.call_count, 1)

    def test_capacity_fallback_only_after_confirmed_empty_run(self):
        self.state(cleaned=True)
        attempts = []

        def launch(args):
            attempts.append(args.availability_zone)
            self.assertEqual((args.max_hourly, args.minutes, args.idle_minutes), (5, 60, 10))
            if len(attempts) == 1:
                self.state(cleaned=True)
                raise bridge.deployment.CommandError("An error occurred (InsufficientInstanceCapacity)")
            self.state()

        with patch.object(self.controller, "_zones", return_value=["us-east-1d", "us-east-1a"]), \
             patch.object(bridge.deployment, "start", side_effect=launch), \
             patch.object(self.controller, "_reconcile"):
            self.controller._start_job()
        self.assertEqual(attempts, ["us-east-1d", "us-east-1a"])

    def test_lost_launch_response_never_falls_back(self):
        self.state(cleaned=True)

        def lost_response(args):
            self.state()
            self.instances = [self.instance("pending")]
            raise bridge.deployment.CommandError("Connection timed out after launch")

        with patch.object(self.controller, "_zones", return_value=["us-east-1d", "us-east-1a"]), \
             patch.object(bridge.deployment, "start", side_effect=lost_response) as launch:
            with self.assertRaisesRegex(bridge.deployment.CommandError, "timed out"):
                self.controller._start_job()
        self.assertEqual(launch.call_count, 1)

    def test_capacity_failure_with_remaining_instance_never_retries(self):
        self.state(cleaned=True)

        def failed(args):
            self.state(cleaned=True)
            self.instances = [self.instance("shutting-down")]
            raise bridge.deployment.CommandError("InsufficientInstanceCapacity")

        with patch.object(self.controller, "_zones", return_value=["us-east-1d", "us-east-1a"]), \
             patch.object(bridge.deployment, "start", side_effect=failed) as launch:
            with self.assertRaises(bridge.deployment.CommandError):
                self.controller._start_job()
        self.assertEqual(launch.call_count, 1)

    def test_stop_during_creation_blocks_next_creation_call(self):
        self.state(cleaned=True)

        def launch(args):
            self.controller._stop_requested.set()
            bridge.deployment.aws(args, "ec2", "run-instances")

        with patch.object(self.controller, "_zones", return_value=["us-east-1d"]), \
             patch.object(bridge.deployment, "start", side_effect=launch):
            with self.assertRaisesRegex(bridge.ControllerError, "cancelled"):
                self.controller._start_job()
        self.assertFalse(any(operation == "run-instances" for _, operation, _ in self.calls))

    def test_shutdown_not_reported_complete_until_terminated(self):
        self.state()
        self.instances = [self.instance("shutting-down")]
        self.controller._reconcile()
        self.assertEqual(self.controller.snapshot()["phase"], "stopping")
        self.assertFalse(self.controller.snapshot()["canStart"])
        self.assertIsNone(self.controller.snapshot()["endpoint"])
        self.assertEqual(self.controller.snapshot()["resourceUsage"], "active")
        self.assertEqual(self.controller.snapshot()["resourceSummary"]["instanceStates"], ["shutting-down"])
        self.assertEqual(self.mutations, [])

    def test_deletion_acknowledgment_is_not_confirmation(self):
        self.state(cleaned=True)
        self.instances = [self.instance("terminated")]
        self.volumes = [{"VolumeId": "vol-test", "State": "deleting"}]
        with patch.object(bridge.deployment, "cleanup") as cleanup:
            self.controller._reconcile()
        cleanup.assert_called_once()
        self.assertEqual(self.controller.snapshot()["phase"], "stopping")
        self.assertFalse(self.controller.snapshot()["canStart"])
        self.volumes.clear()
        self.controller._reconcile()
        self.assertEqual(self.controller.snapshot()["phase"], "stopped")

    def test_session_expiry_terminates_without_model_or_ssh_requests(self):
        self.state()
        item = self.instance()
        item["LaunchTime"] = bridge._iso(time.time() - 3601)
        self.instances = [item]
        self.controller._reconcile()
        self.assertEqual(self.controller.snapshot()["phase"], "stopping")
        self.assertEqual(self.mutations[0][0], "terminate-instances")

    def test_ready_requires_verified_shutdown_guards(self):
        self.state()
        self.instances = [self.instance()]
        probe = {"health": {"status": "ok"}, "expiryActive": True, "expiryConfigured": True, "idleActive": False}
        with patch.object(self.controller, "_ensure_tunnel"), patch.object(self.controller, "_probe", return_value=probe):
            with self.assertRaisesRegex(bridge.ControllerError, "shutdown safeguards"):
                self.controller._reconcile()
        self.assertTrue(self.controller._stop_requested.is_set())
        self.assertEqual(len(self.mutations), 1)
        self.assertNotEqual(self.controller.snapshot()["phase"], "ready")

    def test_ready_requires_owned_tunnel_and_health(self):
        self.state()
        self.instances = [self.instance()]
        probe = {"health": {"status": "ok"}, "expiryActive": True, "expiryConfigured": True, "idleActive": True}
        self.controller._port = 40123
        with patch.object(self.controller, "_ensure_tunnel"), patch.object(self.controller, "_probe", return_value=probe), \
             patch.object(self.controller, "_tunnel_healthy", return_value=True), patch.object(self.controller, "_save_control"):
            self.controller._reconcile()
        status = self.controller.snapshot()
        self.assertEqual(status["phase"], "ready")
        self.assertEqual(status["endpoint"], "http://127.0.0.1:40123")
        self.assertEqual(status["hourlyUsd"], 4.62413)
        self.assertTrue(status["canStop"])

    def test_ssh_timeout_refreshes_single_ip_rule_before_retrying_tunnel(self):
        self.state()
        self.instances = [self.instance()]
        self.controller._last_probe_error = "ssh: connect to host port 22: Operation timed out"
        with patch.object(self.controller, "_ensure_tunnel"), patch.object(self.controller, "_probe", return_value=None), \
             patch.object(self.controller, "_stop_tunnel") as stop, \
             patch.object(bridge.deployment, "refresh_ssh_ingress", return_value=True) as refresh:
            self.controller._reconcile()
        refresh.assert_called_once()
        stop.assert_called_once()
        self.assertIn("public IP changed", self.controller.snapshot()["detail"])

    def test_failed_model_service_triggers_termination(self):
        self.state()
        self.instances = [self.instance()]
        with patch.object(self.controller, "_ensure_tunnel"), \
             patch.object(self.controller, "_probe", return_value={"modelFailed": True}):
            with self.assertRaisesRegex(bridge.ControllerError, "model service failed"):
                self.controller._reconcile()
        self.assertTrue(self.controller._stop_requested.is_set())
        self.assertEqual(len(self.mutations), 1)
        self.assertIsNotNone(self.controller._action_error)

    def test_long_shutdown_uses_force_only_after_four_minutes(self):
        self.state()
        self.instances = [self.instance("shutting-down")]
        self.controller._shutting_since = time.time() - 241
        self.controller._reconcile()
        self.assertEqual(len(self.mutations), 1)
        self.assertIn("--force", self.mutations[0][1])
        self.assertIn("--skip-os-shutdown", self.mutations[0][1])
        self.controller._reconcile()
        self.assertEqual(len(self.mutations), 1)

    def test_failed_start_remains_visible_after_resource_cleanup(self):
        self.state(cleaned=True)
        self.instances = [self.instance("terminated")]
        self.controller._error(bridge.ControllerError("Insufficient capacity in all zones"), action=True)
        self.controller._reconcile()
        status = self.controller.snapshot()
        self.assertEqual(status["phase"], "error")
        self.assertIn("Insufficient capacity", status["detail"])
        self.assertTrue(status["canStart"])
        self.assertFalse(status["canStop"])

    def test_offline_close_never_spawns_cleanup_or_mutates_aws(self):
        self.state(cleaned=True)
        self.instances = [self.instance("terminated")]
        self.controller._reconcile()
        with patch.object(self.controller, "_detach_cleanup") as detached:
            self.controller.close(continue_cleanup=True)
        detached.assert_not_called()
        self.assertEqual(self.mutations, [])

    def test_live_close_schedules_detached_cleanup(self):
        self.state()
        with patch.object(self.controller, "_detach_cleanup") as detached:
            self.controller.close(continue_cleanup=True)
        detached.assert_called_once()
        self.assertTrue(self.controller._stop_requested.is_set())

    def test_file_lock_prevents_second_controller(self):
        first = bridge.Controller(self.directory, self.path, monitor=False)
        self.addCleanup(first.close)
        with self.assertRaisesRegex(bridge.ControllerError, "already running"):
            bridge.Controller(self.directory, self.path, monitor=False)

    def test_probe_uses_only_fixed_readonly_command_and_has_timeout(self):
        state = self.state()
        with patch.object(bridge.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, '{"health": null}', '')) as run:
            self.assertEqual(self.controller._probe(state, self.instance()), {"health": None})
        command = run.call_args[0][0]
        self.assertEqual(command[-1], bridge.REMOTE_PROBE)
        self.assertEqual(run.call_args[1]["timeout"], 30)
        self.assertNotIn("/v1/chat", bridge.REMOTE_PROBE)
        self.assertNotIn("sudo", bridge.REMOTE_PROBE)

    def test_owned_tunnel_binds_only_loopback_and_does_not_use_fixed_port(self):
        state = self.state()
        process = Mock(pid=12345)
        process.poll.return_value = None
        with patch.object(bridge.subprocess, "Popen", return_value=process) as spawn:
            self.controller._ensure_tunnel(state, self.instance())
        command = spawn.call_args[0][0]
        forward = command[command.index("-L") + 1]
        self.assertEqual(forward, "127.0.0.1:{}:127.0.0.1:8080".format(self.controller._port))
        self.assertIn("ExitOnForwardFailure=yes", command)
        self.assertIn("ServerAliveInterval=30", command)
        self.assertIn("-S", command)
        self.controller._stop_tunnel()
        process.terminate.assert_called_once()

    def test_no_state_off_confirmation_inventories_all_tagged_resource_types(self):
        self.controller._reconcile()
        status = self.controller.snapshot()
        self.assertEqual(status["phase"], "stopped")
        self.assertEqual(status["resourceUsage"], "none")
        self.assertEqual(status["resourceSummary"], {"instances": 0, "volumes": 0,
                         "securityGroups": 0, "keyPairs": 0, "instanceStates": []})
        self.assertIsNotNone(status["resourcesCheckedAt"])
        inventory_calls = self.calls[:4]
        self.assertEqual({operation for _, operation, _ in inventory_calls}, {
            "describe-instances", "describe-volumes", "describe-security-groups", "describe-key-pairs"})
        for _, _, options in inventory_calls:
            self.assertIn("Name=tag:ManagedBy,Values=" + bridge.deployment.OWNER, options)
            self.assertFalse(any(str(option).startswith("Name=tag:RunId") for option in options))
        self.assertEqual(self.mutations, [])

    def test_no_state_orphan_group_is_cleanup_not_off_and_blocks_launch(self):
        self.groups = [{"GroupId": "sg-old", "Tags": self.instance(run_id="b" * 32)["Tags"]}]
        self.controller._reconcile()
        status = self.controller.snapshot()
        self.assertEqual(status["phase"], "error")
        self.assertEqual(status["resourceUsage"], "cleanup")
        self.assertEqual(status["resourceSummary"]["securityGroups"], 1)
        self.assertTrue(status["canStop"])
        self.assertFalse(status["canStart"])
        with patch.object(bridge.deployment, "start") as launch:
            with self.assertRaisesRegex(bridge.ControllerError, "another or unrecorded run"):
                self.controller._start_job()
        launch.assert_not_called()
        self.assertEqual(self.mutations, [])

    def test_old_run_disk_prevents_off_even_when_current_run_is_fully_clean(self):
        self.state(cleaned=True)
        self.instances = [self.instance("terminated")]
        self.volumes = [{"VolumeId": "vol-older", "State": "available", "Tags": self.instance(run_id="b" * 32)["Tags"]}]
        self.controller._reconcile()
        status = self.controller.snapshot()
        self.assertEqual(status["resourceUsage"], "cleanup")
        self.assertEqual(status["resourceSummary"]["volumes"], 1)
        self.assertNotEqual(status["phase"], "stopped")
        self.assertTrue(status["canStop"])
        self.assertFalse(status["canStart"])
        self.assertEqual(self.mutations, [])

    def test_partial_inventory_failure_preserves_last_evidence_but_marks_unknown(self):
        self.instances = [self.instance()]
        self.controller._inventory_resources()
        before = self.controller.snapshot()

        def failure(args, service, operation, *options):
            if operation == "describe-key-pairs":
                raise bridge.deployment.CommandError("AWS credentials expired")
            return self.aws(args, service, operation, *options)

        self.instances.clear()
        with patch.object(bridge.deployment, "aws", side_effect=failure):
            with self.assertRaisesRegex(bridge.ControllerError, "Could not verify"):
                self.controller._inventory_resources()
        status = self.controller.snapshot()
        self.assertEqual(status["resourceUsage"], "unknown")
        self.assertEqual(status["resourceSummary"], before["resourceSummary"])
        self.assertEqual(status["resourcesCheckedAt"], before["resourcesCheckedAt"])
        self.assertIn("credentials expired", status["lastResourceError"])
        self.assertTrue(status["canStop"])
        self.assertFalse(status["canStart"])
        self.assertIsNone(status["endpoint"])

    def test_allocated_stopping_instances_remain_active_until_terminated(self):
        self.instances = [self.instance("shutting-down"), dict(self.instance("stopped"), InstanceId="i-stopped")]
        self.controller._inventory_resources()
        status = self.controller.snapshot()
        self.assertEqual(status["resourceUsage"], "active")
        self.assertEqual(status["resourceSummary"]["instances"], 2)
        self.assertEqual(status["resourceSummary"]["instanceStates"], ["shutting-down", "stopped"])

    def test_stale_local_poll_cannot_renew_off_confirmation(self):
        self.controller._reconcile()
        before = self.controller.snapshot()
        self.controller._inventory_epoch = time.monotonic() - 61
        calls = len(self.calls)
        status = self.controller.status()
        self.assertEqual(len(self.calls), calls)
        self.assertEqual(status["resourcesCheckedAt"], before["resourcesCheckedAt"])
        self.assertEqual(status["resourceSummary"], before["resourceSummary"])
        self.assertEqual(status["resourceUsage"], "unknown")
        self.assertEqual(status["phase"], "checking")
        self.assertFalse(status["canStart"])
        self.assertTrue(status["canStop"])

    def test_mutation_invalidates_none_before_effects_or_cloud_ack(self):
        self.controller._reconcile()
        timestamp = self.controller.snapshot()["resourcesCheckedAt"]

        def mutation():
            status = self.controller.snapshot()
            self.assertEqual(status["resourceUsage"], "unknown")
            self.assertEqual(status["resourcesCheckedAt"], timestamp)
            self.assertFalse(status["canStart"])
            self.assertTrue(status["canStop"])

        self.controller._mutate(mutation)

    def test_model_error_does_not_erase_fresh_aws_resource_evidence(self):
        self.instances = [self.instance()]
        self.controller._inventory_resources()
        timestamp = self.controller.snapshot()["resourcesCheckedAt"]
        self.controller._error(bridge.ControllerError("SSH is temporarily unavailable"))
        status = self.controller.snapshot()
        self.assertEqual(status["resourceUsage"], "active")
        self.assertEqual(status["resourcesCheckedAt"], timestamp)
        self.assertIsNone(status["lastResourceError"])
        self.assertTrue(status["canStop"])

    def test_ready_expires_independently_of_fresh_resource_inventory(self):
        self.instances = [self.instance()]
        self.controller._inventory_resources()
        self.controller._set("ready", endpoint="http://127.0.0.1:40123")
        self.controller._ready_epoch = time.monotonic() - 61
        status = self.controller.snapshot()
        self.assertEqual(status["resourceUsage"], "active")
        self.assertEqual(status["phase"], "checking")
        self.assertIsNone(status["endpoint"])

    def test_manual_refresh_is_coalesced_and_timestamps_wait_for_real_inventory(self):
        self.controller._reconcile()
        before = self.controller.snapshot()["resourcesCheckedAt"]
        entered, release = threading.Event(), threading.Event()
        reconcile = self.controller._reconcile

        def pending_refresh():
            entered.set()
            release.wait(2)
            reconcile()

        with patch.object(self.controller, "_reconcile", side_effect=pending_refresh) as refresh:
            status = self.controller.status(refresh=True)
            self.assertTrue(entered.wait(1))
            self.assertTrue(status["isRefreshing"])
            self.controller.status(refresh=True)
            self.assertEqual(self.controller.snapshot()["resourcesCheckedAt"], before)
            release.set()
            self.controller._refresh_worker.join(2)
        self.assertEqual(refresh.call_count, 1)
        self.assertFalse(self.controller.snapshot()["isRefreshing"])
        self.assertEqual(self.controller.snapshot()["resourceUsage"], "none")

    def test_slow_complete_inventory_is_not_published_as_fresh(self):
        self.controller._reconcile()
        before = self.controller.snapshot()
        with patch.object(bridge.time, "monotonic", side_effect=[100.0, 161.0]):
            with self.assertRaisesRegex(bridge.ControllerError, "more than 60 seconds"):
                self.controller._inventory_resources()
        status = self.controller.snapshot()
        self.assertEqual(status["resourceUsage"], "unknown")
        self.assertEqual(status["resourcesCheckedAt"], before["resourcesCheckedAt"])
        self.assertIn("no longer current", status["lastResourceError"])

    def test_verified_off_clears_prior_session_identity_price_and_deadline(self):
        self.state(cleaned=True)
        self.controller._set(instanceId="i-prior", zone="us-east-1d", hourlyUsd=4.62,
                             expiresAt="2026-10-20T05:53:08Z", elapsedSeconds=1800)
        self.controller._reconcile()
        status = self.controller.snapshot()
        self.assertEqual(status["phase"], "stopped")
        for field in ("instanceId", "zone", "hourlyUsd", "expiresAt"):
            self.assertIsNone(status[field])
        self.assertEqual(status["elapsedSeconds"], 0)

    def test_account_switch_cannot_publish_zero_inventory_for_saved_run(self):
        self.state(cleaned=True)
        self.controller._reconcile()
        before = self.controller.snapshot()

        def wrong_account(args, service, operation, *options):
            if operation == "get-caller-identity":
                return {"Account": "different-account"}
            return self.aws(args, service, operation, *options)

        with patch.object(bridge.deployment, "aws", side_effect=wrong_account):
            with self.assertRaisesRegex(bridge.ControllerError, "account differs"):
                self.controller._reconcile()
        status = self.controller.snapshot()
        self.assertEqual(status["resourceUsage"], "unknown")
        self.assertNotEqual(status["phase"], "stopped")
        self.assertEqual(status["resourcesCheckedAt"], before["resourcesCheckedAt"])
        self.assertTrue(status["canStop"])
        self.assertIn("account differs", status["lastResourceError"])

    def test_queued_start_overrides_monitor_off_and_preserves_cancel(self):
        self.controller._reconcile()
        self.controller._operation.acquire()
        try:
            with patch.object(bridge.deployment, "start") as launch:
                self.controller.start()
                # Simulate a monitor that began before the click finishing late.
                self.controller._inventory_resources()
                self.controller._stopped()
                status = self.controller.snapshot()
                self.assertEqual(status["phase"], "starting")
                self.assertEqual(status["resourceUsage"], "unknown")
                self.assertTrue(status["canStop"])
                self.assertFalse(status["canStart"])
                self.controller.stop()
                self.controller._inventory_resources()
                self.controller._stopped()
                self.assertTrue(self.controller._stop_requested.is_set())
                self.assertEqual(self.controller.snapshot()["phase"], "stopping")
                self.controller._operation.release()
                self.controller._worker.join(2)
                launch.assert_not_called()
        finally:
            if self.controller._operation.locked():
                self.controller._operation.release()
        self.assertEqual(self.controller.snapshot()["phase"], "stopped")
        self.assertEqual(self.controller.snapshot()["resourceUsage"], "none")
        self.assertFalse(self.controller._startup_pending)
        self.assertFalse(self.controller._stop_pending)

    def test_preflight_zero_inventory_does_not_disable_start_cancel(self):
        entered, release = threading.Event(), threading.Event()

        def preflight():
            self.controller._inventory_resources()
            entered.set()
            release.wait(2)

        with patch.object(self.controller, "_start_job", side_effect=preflight):
            self.controller.start()
            self.assertTrue(entered.wait(1))
            status = self.controller.snapshot()
            self.assertEqual(status["phase"], "starting")
            self.assertEqual(status["resourceUsage"], "unknown")
            self.assertTrue(status["canStop"])
            self.assertFalse(status["canStart"])
            release.set()
            self.controller._worker.join(2)

    def test_foreign_run_mismatch_clears_stale_session_financial_fields(self):
        state = self.state(cleaned=True)
        self.controller._set(instanceId="i-old", hourlyUsd=4.62, expiresAt="2026-10-20T05:53:08Z")
        self.instances = [self.instance(run_id="b" * 32)]
        with self.assertRaisesRegex(bridge.ControllerError, "does not match"):
            self.controller._assert_single_run(state)
        status = self.controller.snapshot()
        self.assertIsNone(status["instanceId"])
        self.assertIsNone(status["hourlyUsd"])
        self.assertIsNone(status["expiresAt"])


if __name__ == "__main__":
    unittest.main()
