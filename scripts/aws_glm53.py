#!/usr/bin/env python3
"""Launch one tagged, short-lived GLM-5.3 test server; no changes on `plan`.

Requires the AWS CLI and ssh/ssh-keygen. No AWS credentials are copied to EC2.
All remote mutations are confined to resources created by this helper.
"""

import argparse
import ipaddress
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
import urllib.request
import uuid


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STATE = ROOT / ".aws-glm53" / "state.json"
REGION = "us-east-1"
INSTANCE_TYPE = "g7e.2xlarge"
VCPUS = 8
VOLUME_GIB = 160
LLAMA_COMMIT = "3bb63cbcbfb62056c84fe9e521b0f3d756d29c32"  # b11748
HF_REVISION = "be99016c76c70d84ed8eae126655449b677d0b10"
MODEL_REPO = "BoldingBuilds/GLM-5.3-Flash-Uncensored-GGUF"
SHARDS = {
    "GLM-5.3-Flash-Uncensored-IQ1S-00001-of-00002.gguf": 44984374336,
    "GLM-5.3-Flash-Uncensored-IQ1S-00002-of-00002.gguf": 31810244064,
}
OWNER = "glm53-harness"
SSM_AMI = "/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-24.04/latest/ami-id"
GP3_GIB_MONTH_USD = 0.08
IPV4_HOUR_USD = 0.005


class CommandError(RuntimeError):
    pass


def aws(args, service, operation, *options):
    command = ["aws", "--region", args.region, "--output", "json", "--no-cli-pager"]
    if args.profile:
        command += ["--profile", args.profile]
    command += [service, operation, *map(str, options)]
    result = subprocess.run(command, text=True, capture_output=True, timeout=90)
    if result.returncode:
        raise CommandError(result.stderr.strip() or "AWS CLI command failed")
    return json.loads(result.stdout) if result.stdout.strip() else {}


def save(path, state):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2) + "\n")
    temporary.chmod(0o600)
    temporary.replace(path)


def load(args):
    state = json.loads(args.state.read_text())
    if state.get("owner") != OWNER:
        raise CommandError("State file is not owned by this helper.")
    if state["region"] != args.region:
        raise CommandError("Use the region recorded in this run's state file.")
    account = aws(args, "sts", "get-caller-identity")["Account"]
    if account != state["account"]:
        raise CommandError("AWS account differs from the account that created this run.")
    return state


def owned(resource, state):
    tags = {item["Key"]: item["Value"] for item in resource.get("Tags", [])}
    return tags.get("ManagedBy") == OWNER and tags.get("RunId") == state["run_id"]


def caller_ipv4():
    with urllib.request.urlopen("https://checkip.amazonaws.com", timeout=10) as response:
        address = response.read(64).decode().strip()
    try:
        ip = ipaddress.ip_address(address)
    except ValueError as error:
        raise CommandError("Could not determine a public IPv4 address for /32 SSH ingress.") from error
    if ip.version != 4 or not ip.is_global:
        raise CommandError("Could not determine a public IPv4 address for /32 SSH ingress.")
    return str(ip)


def refresh_ssh_ingress(args, state):
    """Keep one run-owned SSH rule bound to the caller's current public IPv4."""
    group_id = state.get("security_group_id")
    if state.get("owner") != OWNER or not group_id:
        raise CommandError("Run ownership or security group ID is missing; refusing SSH rule change.")
    groups = aws(args, "ec2", "describe-security-groups", "--group-ids", group_id)["SecurityGroups"]
    if len(groups) != 1 or groups[0]["GroupId"] != group_id or not owned(groups[0], state) or groups[0]["GroupName"] != state["name"]:
        raise CommandError("Security group ownership/name differs; refusing SSH rule change.")
    permissions = groups[0].get("IpPermissions", [])
    if len(permissions) > 1:
        raise CommandError("Unexpected SSH ingress rules; refusing automatic change.")
    old_cidr = None
    if permissions:
        permission = permissions[0]
        ranges = permission.get("IpRanges", [])
        if (permission.get("IpProtocol") != "tcp" or permission.get("FromPort") != 22 or
                permission.get("ToPort") != 22 or len(ranges) != 1 or
                any(permission.get(key) for key in ("Ipv6Ranges", "UserIdGroupPairs", "PrefixListIds"))):
            raise CommandError("Unexpected SSH ingress rules; refusing automatic change.")
        old_cidr = ranges[0].get("CidrIp")
        try:
            old_network = ipaddress.ip_network(old_cidr, strict=True)
        except ValueError as error:
            raise CommandError("Unexpected SSH ingress CIDR; refusing automatic change.") from error
        if old_network.version != 4 or old_network.prefixlen != 32 or not old_network.network_address.is_global:
            raise CommandError("Unexpected SSH ingress CIDR; refusing automatic change.")
    new_cidr = caller_ipv4() + "/32"
    if old_cidr == new_cidr:
        return False
    if old_cidr:
        aws(args, "ec2", "revoke-security-group-ingress", "--group-id", group_id,
            "--protocol", "tcp", "--port", "22", "--cidr", old_cidr)
    aws(args, "ec2", "authorize-security-group-ingress", "--group-id", group_id,
        "--protocol", "tcp", "--port", "22", "--cidr", new_cidr)
    return True


def tags(state):
    return [
        {"Key": "Name", "Value": state["name"]},
        {"Key": "ManagedBy", "Value": OWNER},
        {"Key": "RunId", "Value": state["run_id"]},
    ]


def instance_price(args):
    filters = [
        {"Type": "TERM_MATCH", "Field": field, "Value": value}
        for field, value in {
            "instanceType": INSTANCE_TYPE,
            "location": "US East (N. Virginia)",
            "operatingSystem": "Linux",
            "tenancy": "Shared",
            "preInstalledSw": "NA",
            "capacitystatus": "Used",
        }.items()
    ]
    data = aws(args, "pricing", "get-products", "--service-code", "AmazonEC2",
               "--filters", json.dumps(filters))
    prices = set()
    for product_json in data.get("PriceList", []):
        product = json.loads(product_json)
        for offer in product.get("terms", {}).get("OnDemand", {}).values():
            for dimension in offer.get("priceDimensions", {}).values():
                if dimension.get("unit") == "Hrs" and dimension.get("beginRange") == "0":
                    prices.add(float(dimension["pricePerUnit"]["USD"]))
    if len(prices) != 1 or next(iter(prices)) <= 0:
        raise CommandError("Could not verify one unambiguous Linux On-Demand hourly price.")
    return prices.pop()


def resolve_ami(args):
    image_id = aws(args, "ssm", "get-parameter", "--name", SSM_AMI)["Parameter"]["Value"]
    images = aws(args, "ec2", "describe-images", "--image-ids", image_id,
                 "--owners", "amazon")["Images"]
    if len(images) != 1:
        raise CommandError("The public DLAMI parameter did not resolve to an Amazon-owned AMI.")
    image = images[0]
    if image.get("Architecture") != "x86_64" or image.get("State") != "available":
        raise CommandError("The DLAMI architecture or state is unsuitable.")
    if "Ubuntu 24.04" not in image["Name"] or "Ubuntu Pro" in image["Name"]:
        raise CommandError("Expected the ordinary Ubuntu 24.04 Base GPU DLAMI.")
    if image.get("ProductCodes"):
        raise CommandError("AMI has separately billable product codes; refusing this plan.")
    for mapping in image.get("BlockDeviceMappings", []):
        ebs = mapping.get("Ebs")
        if ebs and mapping["DeviceName"] != image["RootDeviceName"]:
            raise CommandError("AMI includes an additional EBS volume outside this budget.")
        if ebs and ebs.get("VolumeSize", 0) > VOLUME_GIB:
            raise CommandError("AMI root volume exceeds the planned {} GiB size.".format(VOLUME_GIB))
    return image


def network(args):
    requested_zone = getattr(args, "availability_zone", None)
    vpcs = aws(args, "ec2", "describe-vpcs", "--filters", "Name=is-default,Values=true")["Vpcs"]
    if len(vpcs) != 1:
        raise CommandError("A default VPC is required; this helper does not alter existing networking.")
    vpc_id = vpcs[0]["VpcId"]
    subnets = aws(args, "ec2", "describe-subnets", "--filters", "Name=vpc-id,Values=" + vpc_id)["Subnets"]
    offerings = aws(args, "ec2", "describe-instance-type-offerings", "--location-type", "availability-zone",
                    "--filters", "Name=instance-type,Values=" + INSTANCE_TYPE)["InstanceTypeOfferings"]
    zones = {item["Location"] for item in offerings}
    if requested_zone and requested_zone not in zones:
        raise CommandError("{} is not offered in requested Availability Zone {}. No resources were created.".format(
            INSTANCE_TYPE, requested_zone))
    tables = aws(args, "ec2", "describe-route-tables", "--filters", "Name=vpc-id,Values=" + vpc_id)["RouteTables"]
    for subnet in sorted(subnets, key=lambda item: item["AvailabilityZone"]):
        if requested_zone and subnet["AvailabilityZone"] != requested_zone:
            continue
        if subnet["AvailabilityZone"] not in zones or subnet["State"] != "available":
            continue
        explicit = [table for table in tables if any(
            association.get("SubnetId") == subnet["SubnetId"] for association in table["Associations"])]
        main = [table for table in tables if any(a.get("Main") for a in table["Associations"])]
        routes = (explicit or main)
        if any(route.get("DestinationCidrBlock") == "0.0.0.0/0" and
               route.get("GatewayId", "").startswith("igw-") and route.get("State") == "active"
               for table in routes for route in table["Routes"]):
            return vpc_id, subnet
    location = " in " + requested_zone if requested_zone else ""
    raise CommandError("No existing public subnet{} offers {}; no networking was changed.".format(
        location, INSTANCE_TYPE))


def plan(args, require_quota=False):
    identity = aws(args, "sts", "get-caller-identity")
    quota = aws(args, "service-quotas", "get-service-quota", "--service-code", "ec2",
                "--quota-code", "L-DB2E81BA")["Quota"]["Value"]
    if require_quota and quota < VCPUS:
        raise CommandError("G/VT On-Demand quota is below {} vCPUs. No resources were created.".format(VCPUS))
    price = instance_price(args)
    estimate = price + VOLUME_GIB * GP3_GIB_MONTH_USD / 730 + IPV4_HOUR_USD
    if estimate > args.max_hourly:
        raise CommandError("Estimated ${:.4f}/hour exceeds the ${:.2f}/hour limit.".format(estimate, args.max_hourly))
    image = resolve_ami(args)
    vpc_id, subnet = network(args)
    report = {
        "account": identity["Account"], "region": args.region,
        "instance_type": INSTANCE_TYPE, "instance_usd_per_hour": price,
        "estimated_total_usd_per_hour": round(estimate, 5),
        "root_gp3_gib": VOLUME_GIB, "gp3_usd_per_gib_month": GP3_GIB_MONTH_USD,
        "public_ipv4_usd_per_hour": IPV4_HOUR_USD,
        "price_note": "EC2 price verified live. Storage/IPv4 estimates use published us-east-1 rates; excludes tax and billable outbound traffic.",
        "g_and_vt_ondemand_vcpu_quota": quota, "required_vcpus": VCPUS,
        "ami_id": image["ImageId"], "ami_name": image["Name"],
        "root_device": image["RootDeviceName"],
        "vpc_id": vpc_id, "subnet_id": subnet["SubnetId"],
        "availability_zone": subnet["AvailabilityZone"],
        "llama_cpp_commit": LLAMA_COMMIT, "hf_revision": HF_REVISION,
        "auto_terminate_minutes_after_boot": args.minutes,
        "auto_terminate_idle_minutes": args.idle_minutes,
    }
    print(json.dumps(report, indent=2))
    return report


def idle_watchdog(idle_minutes):
    return '''#!/usr/bin/python3
"""Stop after model inactivity; never count loading or an active generation as idle."""
import json
import subprocess
import time
import urllib.request

last_activity = None
previous_tasks = None
while True:
    try:
        with urllib.request.urlopen("http://127.0.0.1:8080/slots", timeout=3) as response:
            slots = json.load(response)
        if not isinstance(slots, list) or not slots:
            raise ValueError("No slots reported")
        # llama.cpp b11748 preserves id_task from the previous completed task,
        # so even a request completing between polls resets the idle timer.
        tasks = tuple((slot["id"], slot.get("id_task")) for slot in slots)
        active = any(slot["is_processing"] for slot in slots)
        now = time.monotonic()
        if last_activity is None or active or tasks != previous_tasks:
            last_activity = now
        previous_tasks = tasks
        if not active and now - last_activity >= IDLE_SECONDS:
            subprocess.run(["/usr/sbin/shutdown", "-h", "now"], check=True)
            break
    except Exception as error:
        # The independent hard lifetime timer still bounds failed starts or API outages.
        print("Idle check unavailable:", type(error).__name__, flush=True)
    time.sleep(5)
'''.replace("IDLE_SECONDS", str(idle_minutes * 60))


def user_data(minutes, idle_minutes=10):
    downloads = []
    for name, size in SHARDS.items():
        url = "https://huggingface.co/{}/resolve/{}/{}".format(MODEL_REPO, HF_REVISION, name)
        downloads.append("curl --fail --location --silent --show-error --retry 5 --retry-all-errors --output {} {}\n"
                         "test \"$(stat -c %s {})\" = {}\n".format(
                             shlex.quote(name + ".part"), shlex.quote(url), shlex.quote(name + ".part"), size) +
                         "mv {} {}".format(shlex.quote(name + ".part"), shlex.quote(name)))
    first = next(iter(SHARDS))
    return """#!/bin/bash
set -Eeuo pipefail
exec >>/var/log/glm53-setup.log 2>&1
trap 'rc=$?; printf "GLM setup failed at line %s (exit %s): %s\\n" "$LINENO" "$rc" "$BASH_COMMAND" >/dev/console; tail -n 80 /var/log/glm53-setup.log >/dev/console || true; /usr/sbin/shutdown -h now' ERR
# Install this timer before downloads or builds. EC2 maps guest shutdown to termination.
cat >/etc/systemd/system/glm53-expiry.service <<'SERVICE'
[Unit]
Description=Terminate the temporary GLM test instance
[Service]
Type=oneshot
ExecStart=/usr/sbin/shutdown -h now
SERVICE
cat >/etc/systemd/system/glm53-expiry.timer <<'TIMER'
[Unit]
Description=GLM test lifetime limit
[Timer]
OnBootSec=MINUTESmin
Unit=glm53-expiry.service
[Install]
WantedBy=timers.target
TIMER
systemctl daemon-reload
systemctl enable --now glm53-expiry.timer
export DEBIAN_FRONTEND=noninteractive
apt-get update -q
apt-get install -y --no-install-recommends build-essential cmake git curl libcurl4-openssl-dev libssl-dev
export PATH=/usr/local/cuda/bin:$PATH
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p /opt/glm53/models
# Fetch the pinned weights while CUDA compiles. -E inherits the shutdown trap.
(
    cd /opt/glm53/models
DOWNLOADS
) &
download_pid=$!
git init /opt/glm53/llama.cpp
git -C /opt/glm53/llama.cpp remote add origin https://github.com/ggml-org/llama.cpp.git
git -C /opt/glm53/llama.cpp fetch --depth=1 origin LLAMA_REV
git -C /opt/glm53/llama.cpp checkout --detach FETCH_HEAD
test "$(git -C /opt/glm53/llama.cpp rev-parse HEAD)" = LLAMA_REV
cmake -S /opt/glm53/llama.cpp -B /opt/glm53/llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build /opt/glm53/llama.cpp/build --target llama-server -j 4
# Do not start the model until both its binary and every checked shard are ready.
wait "$download_pid"
chown -R ubuntu:ubuntu /opt/glm53
cat >/etc/systemd/system/glm53.service <<'SERVICE'
[Unit]
Description=Temporary GLM-5.3 llama.cpp server
After=network-online.target
[Service]
User=ubuntu
WorkingDirectory=/opt/glm53
ExecStart=/opt/glm53/llama.cpp/build/bin/llama-server --model /opt/glm53/models/FIRST_SHARD --alias glm-5.3-flash --host 127.0.0.1 --port 8080 --gpu-layers all --ctx-size 8192 --parallel 1 --batch-size 256 --ubatch-size 128 --flash-attn on --cache-ram 0 --jinja --reasoning-budget 1024 --reasoning-format deepseek --temp 0 --seed 0 --repeat-penalty 1.1 --repeat-last-n 256
Restart=no
NoNewPrivileges=yes
PrivateTmp=yes
[Install]
WantedBy=multi-user.target
SERVICE
systemctl daemon-reload
systemctl enable --now glm53.service
cat >/opt/glm53/idle-watchdog.py <<'PYTHON'
IDLE_WATCHDOG
PYTHON
chmod 755 /opt/glm53/idle-watchdog.py
cat >/etc/systemd/system/glm53-idle.service <<'SERVICE'
[Unit]
Description=Terminate GLM test instance after model inactivity
After=glm53.service
[Service]
ExecStart=/usr/bin/python3 -u /opt/glm53/idle-watchdog.py
Restart=on-failure
RestartSec=5
[Install]
WantedBy=multi-user.target
SERVICE
systemctl daemon-reload
systemctl enable --now glm53-idle.service
echo "GLM service started; check /health and journalctl -u glm53. Hard expiry and idle termination are active."
""".replace("MINUTES", str(minutes)).replace("LLAMA_REV", LLAMA_COMMIT).replace(
        "DOWNLOADS", "\n".join(downloads)).replace("FIRST_SHARD", first).replace(
        "IDLE_WATCHDOG", idle_watchdog(idle_minutes))


def discover_instance(args, state):
    data = aws(args, "ec2", "describe-instances", "--filters",
               "Name=tag:RunId,Values=" + state["run_id"], "Name=tag:ManagedBy,Values=" + OWNER)
    instances = [item for reservation in data["Reservations"] for item in reservation["Instances"]]
    if state.get("instance_id"):
        known = aws(args, "ec2", "describe-instances", "--filters",
                    "Name=instance-id,Values=" + state["instance_id"])
        instances.extend(item for reservation in known["Reservations"] for item in reservation["Instances"])
        instances = list({item["InstanceId"]: item for item in instances}.values())
    if len(instances) > 1:
        raise CommandError("More than one instance has this run ID; inspect AWS before cleanup.")
    if instances and not owned(instances[0], state):
        raise CommandError("Instance ownership tags do not match.")
    return instances[0] if instances else None


def start(args):
    if args.state.exists() and not json.loads(args.state.read_text()).get("cleaned"):
        raise CommandError("An uncleared run already exists. Use status/cleanup before starting another.")
    report = plan(args, require_quota=True)
    ip = caller_ipv4()
    run_id = uuid.uuid4().hex
    state = {"owner": OWNER, "run_id": run_id, "name": "glm53-test-" + run_id[:10],
             "region": args.region, "account": report["account"], "plan": report,
             "created_epoch": time.time(), "cleaned": False}
    save(args.state, state)
    key_path = args.state.parent / (state["name"] + ".pem")
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", state["name"], "-f", str(key_path)], check=True)
    key_path.chmod(0o600)
    state["key_path"] = str(key_path)
    state["key_name"] = state["name"]
    save(args.state, state)
    try:
        aws(args, "ec2", "import-key-pair", "--key-name", state["key_name"],
            "--public-key-material", "fileb://" + str(key_path) + ".pub", "--tag-specifications",
            json.dumps([{"ResourceType": "key-pair", "Tags": tags(state)}]))
        group = aws(args, "ec2", "create-security-group", "--group-name", state["name"],
                    "--description", "Temporary GLM test: SSH from one caller only", "--vpc-id", report["vpc_id"],
                    "--tag-specifications", json.dumps([{"ResourceType": "security-group", "Tags": tags(state)}]))
        state["security_group_id"] = group["GroupId"]
        save(args.state, state)
        aws(args, "ec2", "authorize-security-group-ingress", "--group-id", group["GroupId"],
            "--protocol", "tcp", "--port", "22", "--cidr", ip + "/32")
        boot_file = args.state.parent / (state["name"] + "-user-data.sh")
        boot_file.write_text(user_data(args.minutes, args.idle_minutes))
        boot_file.chmod(0o600)
        spec = {
            "ImageId": report["ami_id"], "InstanceType": INSTANCE_TYPE,
            "MinCount": 1, "MaxCount": 1, "ClientToken": run_id,
            "KeyName": state["key_name"], "InstanceInitiatedShutdownBehavior": "terminate",
            "MetadataOptions": {"HttpTokens": "required", "HttpEndpoint": "enabled"},
            "NetworkInterfaces": [{"DeviceIndex": 0, "SubnetId": report["subnet_id"],
                                   "Groups": [group["GroupId"]], "AssociatePublicIpAddress": True,
                                   "DeleteOnTermination": True}],
            "BlockDeviceMappings": [{"DeviceName": report["root_device"], "Ebs": {
                "VolumeSize": VOLUME_GIB, "VolumeType": "gp3", "Encrypted": True,
                "Iops": 3000, "Throughput": 125, "DeleteOnTermination": True}}],
            "TagSpecifications": [{"ResourceType": kind, "Tags": tags(state)} for kind in ["instance", "volume"]],
        }
        launched = aws(args, "ec2", "run-instances", "--cli-input-json", json.dumps(spec),
                       "--user-data", "file://" + str(boot_file))
        state["instance_id"] = launched["Instances"][0]["InstanceId"]
        save(args.state, state)
        print("Started {}. Run status, then tunnel. Run cleanup after testing.".format(state["instance_id"]))
        print("Auto-termination: {} minutes idle, at most {} minutes after boot. Verify the timer and watchdog over SSH.".format(args.idle_minutes, args.minutes))
    except BaseException:
        print("Start did not finish. Attempting cleanup of this run's resources.", file=sys.stderr)
        try:
            cleanup(args)
        except Exception as error:
            print("Automatic cleanup could not finish: {}. State is saved; retry cleanup.".format(error), file=sys.stderr)
        raise


def ssh_command(args, state, instance):
    address = instance.get("PublicIpAddress") if instance else None
    if not address:
        raise CommandError("Instance has no public IP yet, or has already terminated.")
    return ["ssh", "-i", state["key_path"], "-o", "IdentitiesOnly=yes", "-o", "ConnectTimeout=10",
            "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=3",
            "-o", "StrictHostKeyChecking=accept-new", "-o", "UserKnownHostsFile=" + str(args.state.parent / "known_hosts"),
            "ubuntu@" + address]


def status(args):
    state = load(args)
    instance = discover_instance(args, state)
    print(json.dumps({"instance_id": instance.get("InstanceId") if instance else None,
                      "state": instance.get("State", {}).get("Name") if instance else "not found",
                      "public_ip": instance.get("PublicIpAddress") if instance else None,
                      "cleaned": state.get("cleaned", False)}, indent=2))
    if instance and instance.get("PublicIpAddress"):
        check = "sudo systemctl list-timers glm53-expiry.timer; sudo systemctl is-active glm53-idle; sudo tail -n 30 /var/log/glm53-setup.log; sudo journalctl -u glm53 --no-pager -n 30; curl -s http://127.0.0.1:8080/health"
        print("Read-only remote check:\n" + shlex.join(ssh_command(args, state, instance) + [check]))


def terminate(args, state):
    instance = discover_instance(args, state)
    if instance and instance["State"]["Name"] not in {"terminated", "shutting-down"}:
        aws(args, "ec2", "terminate-instances", "--instance-ids", instance["InstanceId"])
        print("Termination requested for " + instance["InstanceId"])
    return instance


def cleanup(args):
    state = load(args)
    instance = terminate(args, state)
    if instance and instance["State"]["Name"] != "terminated":
        print("Instance is terminating. Run cleanup again after termination to remove the group and key.")
        return
    # Discover by tags even if create-security-group succeeded but its response
    # was lost before GroupId could be persisted.
    groups = aws(args, "ec2", "describe-security-groups", "--filters",
                 "Name=tag:RunId,Values=" + state["run_id"],
                 "Name=tag:ManagedBy,Values=" + OWNER)["SecurityGroups"]
    if state.get("security_group_id"):
        groups.extend(aws(args, "ec2", "describe-security-groups", "--filters",
                          "Name=group-id,Values=" + state["security_group_id"])["SecurityGroups"])
        groups = list({group["GroupId"]: group for group in groups}.values())
    for group in groups:
        if not owned(group, state) or group["GroupName"] != state["name"]:
            raise CommandError("Security group ownership/name differs; refusing deletion.")
        if state.get("security_group_id") and group["GroupId"] != state["security_group_id"]:
            raise CommandError("Security group ID differs from saved state; refusing deletion.")
        aws(args, "ec2", "delete-security-group", "--group-id", group["GroupId"])
    state.pop("security_group_id", None)
    save(args.state, state)
    if state.get("key_name"):
        keys = aws(args, "ec2", "describe-key-pairs", "--filters",
                   "Name=key-name,Values=" + state["key_name"])["KeyPairs"]
        if keys:
            if not owned(keys[0], state):
                raise CommandError("Key pair ownership tags differ; refusing deletion.")
            aws(args, "ec2", "delete-key-pair", "--key-name", state["key_name"])
    volumes = aws(args, "ec2", "describe-volumes", "--filters",
                  "Name=tag:RunId,Values=" + state["run_id"], "Name=tag:ManagedBy,Values=" + OWNER)["Volumes"]
    for volume in volumes:
        if not owned(volume, state) or volume["State"] != "available":
            raise CommandError("A run-owned volume is still attached or changing state; retry cleanup later.")
        aws(args, "ec2", "delete-volume", "--volume-id", volume["VolumeId"])
    state["cleaned"] = True
    state["cleaned_epoch"] = time.time()
    save(args.state, state)
    if state.get("key_path"):
        path = Path(state["key_path"])
        if path.parent.resolve() == args.state.parent.resolve() and path.name == state["name"] + ".pem":
            path.unlink(missing_ok=True)
            Path(str(path) + ".pub").unlink(missing_ok=True)
    print("Run-owned instance, EBS volumes, security group and AWS key pair are removed. State retained for audit.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "start", "status", "tunnel", "stop", "cleanup", "user-data"])
    parser.add_argument("--region", default=REGION)
    parser.add_argument("--availability-zone", help="Use an existing public subnet in this Availability Zone.")
    parser.add_argument("--profile")
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    parser.add_argument("--max-hourly", type=float, default=5.0)
    parser.add_argument("--minutes", type=int, default=60)
    parser.add_argument("--idle-minutes", type=int, default=10)
    parser.add_argument("--local-port", type=int, default=18080)
    args = parser.parse_args()
    args.state = args.state.expanduser().resolve()
    if args.region != REGION:
        parser.error("This reviewed deployment is limited to us-east-1.")
    if not 1 <= args.minutes <= 60 or not 0 < args.max_hourly <= 5:
        parser.error("Lifetime must be 1–60 minutes and budget at most $5/hour.")
    if not 1 <= args.idle_minutes <= 30:
        parser.error("Idle timeout must be 1–30 minutes.")
    if not 1024 <= args.local_port <= 65535:
        parser.error("Local tunnel port must be between 1024 and 65535.")
    if args.action == "user-data":
        print(user_data(args.minutes, args.idle_minutes))
        return 0
    if not shutil.which("aws"):
        parser.error("AWS CLI is required.")
    try:
        if args.action == "plan": plan(args)
        elif args.action == "start": start(args)
        elif args.action == "status": status(args)
        elif args.action == "cleanup": cleanup(args)
        elif args.action == "stop": terminate(args, load(args))
        elif args.action == "tunnel":
            state = load(args)
            command = ssh_command(args, state, discover_instance(args, state))
            command[1:1] = ["-NT", "-o", "ExitOnForwardFailure=yes", "-L",
                            "127.0.0.1:{}:127.0.0.1:8080".format(args.local_port)]
            print("Forwarding http://127.0.0.1:{}/v1 to the private model server. Ctrl-C closes the tunnel.".format(args.local_port), flush=True)
            return subprocess.call(command)
    except (CommandError, OSError, ValueError, subprocess.SubprocessError) as error:
        print("Error: " + str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
