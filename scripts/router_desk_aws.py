#!/usr/bin/env python3
"""Private, JSON-lines AWS lifecycle bridge for Router Desk.

Only an explicit start request may create a server. The existing deployment
helper owns all EC2 changes and its pinned model, budget, and shutdown limits.
The monitor reconnects an existing run and removes resources after termination.
"""

import argparse
from collections import deque
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from urllib import request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import aws_glm53 as deployment

DIRECTORY = ROOT / ".aws-glm53"
ACTIVE_STATES = {"pending", "running", "stopping", "stopped", "shutting-down"}
CREATING_OPERATIONS = {"import-key-pair", "create-security-group", "authorize-security-group-ingress", "run-instances"}
MAX_LINE = 1024 * 1024
MAX_LOGS = 12
EVIDENCE_TTL = 60
RESOURCE_SCOPE = "GLM-managed resources in us-east-1"

# This is a fixed read-only probe. No user text is interpolated into SSH commands.
REMOTE_PROBE = "python3 - <<'GLM_ROUTER_PROBE'\n" + r'''
import json, pathlib, subprocess, urllib.request
def active(unit):
    p = subprocess.run(['systemctl', 'is-active', unit], capture_output=True, text=True, timeout=5)
    return p.stdout.strip() == 'active'
def failed(unit):
    p = subprocess.run(['systemctl', 'is-failed', unit], capture_output=True, text=True, timeout=5)
    return p.stdout.strip() == 'failed'
timer = pathlib.Path('/etc/systemd/system/glm53-expiry.timer')
configured = timer.exists() and 'OnBootSec=60min' in timer.read_text().splitlines()
health = None
try:
    with urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=3) as response:
        health = json.loads(response.read(4096))
except Exception:
    pass
shards = []
for name, expected in {
    'GLM-5.3-Flash-Uncensored-IQ1S-00001-of-00002.gguf': 44984374336,
    'GLM-5.3-Flash-Uncensored-IQ1S-00002-of-00002.gguf': 31810244064,
}.items():
    path = pathlib.Path('/opt/glm53/models') / name
    if not path.exists():
        path = pathlib.Path(str(path) + '.part')
    size = path.stat().st_size if path.exists() else 0
    shards.append({'bytes': size, 'expected': expected, 'complete': size == expected and not str(path).endswith('.part')})
lines = []
log = pathlib.Path('/var/log/glm53-setup.log')
if log.exists():
    with log.open('rb') as stream:
        stream.seek(max(0, log.stat().st_size - 4096))
        lines = stream.read(4096).decode('utf-8', errors='replace').replace('\r', '\n').splitlines()[-5:]
print(json.dumps({'expiryActive': active('glm53-expiry.timer'), 'expiryConfigured': configured,
                  'idleActive': active('glm53-idle.service'), 'modelActive': active('glm53.service'),
                  'modelFailed': failed('glm53.service'),
                  'health': health, 'shards': shards, 'logs': [line[-250:] for line in lines]}))
''' + "\nGLM_ROUTER_PROBE"


class ControllerError(RuntimeError):
    pass


def _iso(epoch):
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat().replace("+00:00", "Z")


def _epoch(value, fallback):
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
        except ValueError:
            pass
    return fallback


class Controller:
    def __init__(self, directory=DIRECTORY, state_path=None, monitor=True, acquire_lock=True):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.control_path = self.directory / "router-desk.json"
        self.log_path = self.directory / "router-desk.log"
        self.args = SimpleNamespace(
            state=Path(state_path or deployment.DEFAULT_STATE), region=deployment.REGION,
            profile=None, max_hourly=5.0, minutes=60, idle_minutes=10,
            availability_zone=None, local_port=0,
        )
        self._lock_file = None
        if acquire_lock:
            self._lock_file = (self.directory / "router-desk.lock").open("a+")
            os.chmod(self._lock_file.name, 0o600)
            try:
                fcntl.flock(self._lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                self._lock_file.close()
                raise ControllerError("Another Router Desk AWS controller is already running.") from None
        self._mutex = threading.RLock()
        self._operation = threading.Lock()
        self._stop_requested = threading.Event()
        self._closed = threading.Event()
        self._worker = None
        self._monitor = None
        self._tunnel = None
        self._tunnel_log = None
        self._port = None
        self._control_socket = None
        self._run = None
        self._live_instance = False
        self._confirmed_clean_run = None
        self._clean_checked_epoch = 0.0
        self._last_probe = 0.0
        self._last_probe_error = None
        self._last_ssh_ingress_check = None
        self._shutting_since = None
        self._force_sent = False
        self._action_error = None
        self._inventory = None
        self._inventory_epoch = None
        self._ready_epoch = None
        self._refreshing = False
        self._refresh_worker = None
        self._startup_pending = False
        self._stop_pending = False
        self._logs = deque(maxlen=MAX_LOGS)
        self._snapshot = {
            "phase": "checking", "detail": "Checking the saved AWS session…",
            "instanceId": None, "zone": None, "hourlyUsd": None,
            "expiresAt": None, "elapsedSeconds": 0, "canStart": False,
            "canStop": False, "workspace": str(ROOT / "sandbox"),
            "maxHourly": 5, "maxMinutes": 60, "idleMinutes": 10,
            "logs": [], "endpoint": None,
            "resourceUsage": "unknown", "resourcesCheckedAt": None,
            "resourceSummary": None, "resourceScope": RESOURCE_SCOPE,
            "lastResourceError": None, "isRefreshing": False,
        }
        if monitor:
            self._monitor = threading.Thread(target=self._monitor_loop, name="glm-aws-monitor", daemon=True)
            self._monitor.start()

    def snapshot(self):
        with self._mutex:
            refreshing = self._refreshing or (self._refresh_worker is not None and self._refresh_worker.is_alive())
            result = dict(self._snapshot, logs=list(self._logs), isRefreshing=bool(refreshing))
            if result["resourceSummary"] is not None:
                result["resourceSummary"] = dict(result["resourceSummary"],
                                                 instanceStates=list(result["resourceSummary"]["instanceStates"]))
        stale = self._inventory_epoch is None or time.monotonic() - self._inventory_epoch >= EVIDENCE_TTL
        if stale or result["resourceUsage"] == "unknown":
            result.update(resourceUsage="unknown", endpoint=None, canStart=False, canStop=True)
            if result["phase"] in {"ready", "stopped"}:
                result.update(phase="checking", detail="AWS resource usage is not currently verified. Checking AWS will refresh it.")
        elif result["phase"] == "ready" and (self._ready_epoch is None or time.monotonic() - self._ready_epoch >= EVIDENCE_TTL):
            result.update(phase="checking", detail="AWS resources are present; model readiness needs a fresh check.", endpoint=None, canStart=False, canStop=True)
        # A monitor may finish an older read while a user action waits for the
        # operation lock. Queued intent outranks that older lifecycle phase.
        if self._startup_pending or self._stop_pending:
            stopping = self._stop_pending or self._stop_requested.is_set()
            result.update(phase="stopping" if stopping else "starting", endpoint=None,
                          canStart=False, canStop=True)
            if result["resourceUsage"] == "none":
                result["resourceUsage"] = "unknown"
                result["detail"] = ("Canceling startup or checking shutdown; AWS cleanup is not final yet." if stopping else
                                    "Startup is queued or in progress; AWS may allocate resources shortly.")
        if self._run and result["instanceId"] is not None and not self._run.get("cleaned") and result["phase"] not in {"stopped", "checking"}:
            start = self._run.get("launch_epoch", self._run.get("created_epoch", time.time()))
            result["elapsedSeconds"] = max(0, int(time.time() - start))
        return result

    def status(self, refresh=False):
        """A refresh schedules real AWS reads; polling never renews evidence."""
        if refresh:
            with self._mutex:
                if (not self._closed.is_set() and not self._refreshing and
                        not (self._refresh_worker and self._refresh_worker.is_alive())):
                    self._refreshing = True
                    self._refresh_worker = threading.Thread(target=self._refresh_job, name="glm-aws-refresh", daemon=True)
                    self._refresh_worker.start()
        return self.snapshot()

    def _refresh_job(self):
        try:
            with self._operation:
                if not self._closed.is_set():
                    self._reconcile()
        except Exception as error:
            self._error(error)
        finally:
            with self._mutex:
                self._refreshing = False

    def _set(self, phase=None, detail=None, **fields):
        with self._mutex:
            if phase is not None:
                self._snapshot["phase"] = phase
            if detail is not None:
                if detail != self._snapshot["detail"]:
                    self._logs.append(detail[:500])
                    with self.log_path.open("a") as stream:
                        os.chmod(self.log_path, 0o600)
                        stream.write(_iso(time.time()) + " " + detail[:2000] + "\n")
                self._snapshot["detail"] = detail
            self._snapshot.update(fields)

    def _error(self, error, action=False):
        if action:
            self._action_error = str(error)[:1500]
        self._set("error", str(error)[:1500], endpoint=None,
                  canStart=False, canStop=(self._snapshot["resourceUsage"] != "none" or self._live_instance or
                                          bool(self._run and not self._run.get("cleaned"))))

    def _invalidate_resources(self, error=None):
        # Keep the last successful counts and timestamp, but never pass them off
        # as a fresh confirmation after a mutation or failed inventory.
        self._inventory_epoch = None
        fields = {"resourceUsage": "unknown", "endpoint": None, "canStart": False, "canStop": True}
        if error is not None:
            fields["lastResourceError"] = str(error)[:1500]
        self._set(**fields)

    def _mutate(self, operation, *args):
        self._invalidate_resources()
        return operation(*args)

    def _inventory_resources(self):
        """Inventory every tagged run in this region, independently of local state."""
        checked_epoch = time.monotonic()
        checked_at = _iso(time.time())
        try:
            # A successful query in a newly selected AWS account cannot confirm
            # that the saved run in the original account is gone.
            self._read_state(verify_account=True)
            filters = ["Name=tag:ManagedBy,Values=" + deployment.OWNER]
            response = deployment.aws(self.args, "ec2", "describe-instances", "--filters", *filters,
                                      "Name=instance-state-name,Values=" + ",".join(sorted(ACTIVE_STATES)))
            reservations = response["Reservations"]
            if not isinstance(reservations, list):
                raise ValueError("AWS instance inventory was not a list.")
            instances = []
            for reservation in reservations:
                values = reservation["Instances"]
                if not isinstance(values, list):
                    raise ValueError("AWS instance inventory was not a list.")
                for item in values:
                    state = item["State"]["Name"]
                    if state != "terminated":
                        if state not in ACTIVE_STATES:
                            raise ValueError("AWS returned an unrecognized instance state.")
                        instances.append(item)
            inventory = {"instances": instances}
            for key, operation, field in (("volumes", "describe-volumes", "Volumes"),
                                          ("securityGroups", "describe-security-groups", "SecurityGroups"),
                                          ("keyPairs", "describe-key-pairs", "KeyPairs")):
                values = deployment.aws(self.args, "ec2", operation, "--filters", *filters)[field]
                if not isinstance(values, list):
                    raise ValueError("AWS {} inventory was not a list.".format(key))
                inventory[key] = values
            states = sorted(item["State"]["Name"] for item in instances)
            summary = {key: len(values) for key, values in inventory.items()}
            summary["instanceStates"] = states
            usage = ("active" if instances else
                     "cleanup" if any(summary[key] for key in inventory) else "none")
            if time.monotonic() - checked_epoch >= EVIDENCE_TTL:
                raise ControllerError("The AWS inventory took more than 60 seconds; its earliest results are no longer current.")
        except Exception as error:
            self._invalidate_resources(error)
            raise ControllerError("Could not verify AWS resource usage: " + str(error)[:1200]) from error
        self._inventory = inventory
        self._inventory_epoch = checked_epoch
        self._set(resourceUsage=usage, resourcesCheckedAt=checked_at, resourceSummary=summary,
                  lastResourceError=None, canStop=usage != "none")
        return inventory

    def _read_state(self, verify_account=True):
        if not self.args.state.exists():
            return None
        try:
            state = deployment.load(self.args) if verify_account else json.loads(self.args.state.read_text())
            if state.get("owner") != deployment.OWNER or state.get("region") != deployment.REGION:
                raise ControllerError("Saved AWS state does not belong to the reviewed GLM deployment.")
            return state
        except Exception as error:
            self._invalidate_resources("Saved AWS ownership could not be verified: " + str(error))
            raise

    def _active_instances(self):
        data = deployment.aws(self.args, "ec2", "describe-instances", "--filters",
                              "Name=tag:ManagedBy,Values=" + deployment.OWNER,
                              "Name=instance-state-name,Values=" + ",".join(sorted(ACTIVE_STATES)))
        return [item for reservation in data.get("Reservations", []) for item in reservation.get("Instances", [])]

    def _assert_single_run(self, state, instances=None):
        active = self._active_instances() if instances is None else instances
        if len(active) > 1:
            self._clear_current_instance()
            raise ControllerError("Multiple GLM AWS instances are active. Refusing to create another; inspect the saved runs.")
        if active and (not state or not deployment.owned(active[0], state)):
            self._clear_current_instance()
            raise ControllerError("Another GLM AWS run is active and does not match the saved state. No new server was created.")
        return active[0] if active else None

    def _assert_no_foreign_resources(self, state, inventory):
        for values in inventory.values():
            if any(not state or not deployment.owned(item, state) for item in values):
                self._clear_current_instance()
                raise ControllerError("GLM-managed resources from another or unrecorded run remain in us-east-1. No new server was created; inspect the saved runs before cleanup.")

    def _clear_current_instance(self):
        self._set(instanceId=None, zone=None, hourlyUsd=None, expiresAt=None, elapsedSeconds=0, endpoint=None)

    def _zones(self):
        """The helper's public-subnet policy, ordered with the successful zone first."""
        vpcs = deployment.aws(self.args, "ec2", "describe-vpcs", "--filters", "Name=is-default,Values=true")["Vpcs"]
        if len(vpcs) != 1:
            raise ControllerError("An existing default VPC is required.")
        vpc = vpcs[0]["VpcId"]
        subnets = deployment.aws(self.args, "ec2", "describe-subnets", "--filters", "Name=vpc-id,Values=" + vpc)["Subnets"]
        tables = deployment.aws(self.args, "ec2", "describe-route-tables", "--filters", "Name=vpc-id,Values=" + vpc)["RouteTables"]
        offerings = deployment.aws(self.args, "ec2", "describe-instance-type-offerings", "--location-type", "availability-zone",
                                  "--filters", "Name=instance-type,Values=" + deployment.INSTANCE_TYPE)["InstanceTypeOfferings"]
        offered = {item["Location"] for item in offerings}
        eligible = set()
        for subnet in subnets:
            zone = subnet["AvailabilityZone"]
            if zone not in offered or subnet.get("State") != "available":
                continue
            explicit = [table for table in tables if any(a.get("SubnetId") == subnet["SubnetId"] for a in table["Associations"])]
            main = [table for table in tables if any(a.get("Main") for a in table["Associations"])]
            if any(route.get("DestinationCidrBlock") == "0.0.0.0/0" and
                   route.get("GatewayId", "").startswith("igw-") and route.get("State") == "active"
                   for table in explicit or main for route in table["Routes"]):
                eligible.add(zone)
        if not eligible:
            raise ControllerError("No existing public subnet offers the required GPU instance.")
        return sorted(eligible, key=lambda zone: (zone != "us-east-1d", zone))

    def start(self):
        with self._mutex:
            if self._closed.is_set():
                raise ControllerError("The AWS controller is shutting down.")
            if self._worker and self._worker.is_alive():
                return self.snapshot()
            if self._snapshot["phase"] in {"starting", "booting", "loading", "ready", "stopping"}:
                return self.snapshot()
            self._stop_requested.clear()
            self._action_error = None
            self._startup_pending = True
            self._invalidate_resources()
            self._set("starting", "Checking price, quota, and existing GLM resources…", canStart=False, canStop=True)
            self._worker = threading.Thread(target=self._job, args=(self._start_job,), name="glm-aws-start", daemon=True)
            self._worker.start()
        return self.snapshot()

    def stop(self):
        self._stop_requested.set()
        self._action_error = None
        with self._mutex:
            if not self._startup_pending and self.snapshot()["phase"] == "stopped" and self.snapshot()["resourceUsage"] == "none":
                return self.snapshot()
            self._stop_pending = True
            self._invalidate_resources()
            self._set("stopping", "Shutting down the AWS server and removing its resources…",
                      canStart=False, canStop=True, endpoint=None)
            # If creation is in flight it observes this flag before each further
            # creation request and performs cleanup before releasing the lock.
            if not self._worker or not self._worker.is_alive():
                self._worker = threading.Thread(target=self._job, args=(self._stop_job,), name="glm-aws-stop", daemon=True)
                self._worker.start()
        return self.snapshot()

    def _job(self, operation):
        with self._operation:
            try:
                operation()
            except Exception as error:
                self._error(error, action=True)
            finally:
                completed_stop = operation == self._stop_job
                if operation == self._start_job and self._stop_requested.is_set() and not self._closed.is_set():
                    try:
                        self._stop_job()
                        completed_stop = True
                    except Exception as error:
                        self._error(error)
                        completed_stop = True
                with self._mutex:
                    if operation == self._start_job:
                        self._startup_pending = False
                    if completed_stop:
                        self._stop_pending = False
                    if (not self._startup_pending and not self._stop_pending and
                            self._snapshot["resourceUsage"] == "none" and self._snapshot["phase"] in {"stopped", "error"}):
                        self._stop_requested.clear()

    def _start_job(self):
        if self._stop_requested.is_set():
            return
        inventory = self._inventory_resources()
        state = self._read_state()
        active = self._assert_single_run(state, inventory["instances"])
        if active:
            self._run = state
            if active["State"]["Name"] in {"pending", "running"}:
                self._set("booting", "Reconnecting to the existing GLM server; no new instance was launched.", canStop=True)
                self._reconcile()
                return
            self._set("stopping", "An earlier GLM server is shutting down; completing its cleanup first.")
            self._stop_requested.set()
            self._stop_job()
            return
        if state and (not state.get("cleaned") or not self._clean_resources_absent(state)):
            self._run = state
            self._mutate(deployment.cleanup, self.args)
            state = self._read_state()
            if not state.get("cleaned") or not self._clean_resources_absent(state):
                raise ControllerError("An earlier run still has resources. Finish shutdown before starting another server.")
            inventory = self._inventory_resources()
        self._assert_no_foreign_resources(state, inventory)
        if self._snapshot["resourceUsage"] != "none":
            raise ControllerError("GLM AWS resources still remain. Complete cleanup before starting a new server.")
        if self._stop_requested.is_set():
            return
        for zone in self._zones():
            if self._stop_requested.is_set():
                return
            self._assert_single_run(self._read_state())
            self.args.availability_zone = zone
            self._set("starting", "Requesting GPU capacity in {}…".format(zone), zone=zone)
            self._invalidate_resources()
            original_aws = deployment.aws

            def cooperative_aws(args, service, operation, *options):
                if operation in CREATING_OPERATIONS and self._stop_requested.is_set():
                    raise ControllerError("Startup was cancelled; cleaning up any partial resources.")
                if operation in CREATING_OPERATIONS:
                    self._invalidate_resources()
                return original_aws(args, service, operation, *options)

            try:
                deployment.aws = cooperative_aws
                deployment.start(self.args)
            except Exception as error:
                # Only an explicit EC2 capacity refusal permits a different zone.
                # A lost response may have created an instance; never retry that.
                deployment.aws = original_aws
                state = self._read_state()
                self._run = state
                if ("InsufficientInstanceCapacity" not in str(error) or
                        not state or not state.get("cleaned") or
                        self._assert_single_run(state) is not None or
                        not self._clean_resources_absent(state)):
                    raise
                inventory = self._inventory_resources()
                if self._snapshot["resourceUsage"] != "none":
                    raise ControllerError("AWS resources remain after a capacity refusal; no other zone will be started.") from error
                self._set("starting", "No GPU capacity in {}; trying the next available zone.".format(zone))
                continue
            finally:
                deployment.aws = original_aws
            self._run = self._read_state()
            self._confirmed_clean_run = None
            self._force_sent = False
            self._shutting_since = None
            self._last_ssh_ingress_check = None
            self._set("booting", "GPU allocated. Waiting for boot, pinned model download, and CUDA build…", canStop=True)
            self._reconcile()
            return
        raise ControllerError("AWS has no capacity in the eligible zones. No GPU server was left running; try Start again later.")

    def _stop_job(self):
        state = self._read_state()
        if state is None:
            inventory = self._inventory_resources()
            self._assert_single_run(None, inventory["instances"])
            self._stopped()
            return
        self._run = state
        active = self._assert_single_run(state)
        self._stop_tunnel()
        if active and active["State"]["Name"] != "shutting-down":
            self._mutate(deployment.terminate, self.args, state)
        self._reconcile()

    def _clean_resources_absent(self, state):
        instance = deployment.discover_instance(self.args, state)
        if instance and instance["State"]["Name"] != "terminated":
            return False
        filters = ["Name=tag:RunId,Values=" + state["run_id"], "Name=tag:ManagedBy,Values=" + deployment.OWNER]
        volumes = deployment.aws(self.args, "ec2", "describe-volumes", "--filters", *filters)["Volumes"]
        groups = deployment.aws(self.args, "ec2", "describe-security-groups", "--filters", *filters)["SecurityGroups"]
        keys = deployment.aws(self.args, "ec2", "describe-key-pairs", "--filters", *filters)["KeyPairs"]
        return not (volumes or groups or keys)

    def _stopped(self):
        self._stop_tunnel()
        if (self._snapshot["resourceUsage"] != "none" or self._inventory_epoch is None or
                time.monotonic() - self._inventory_epoch >= EVIDENCE_TTL):
            self._set("error", "AWS has not confirmed that all GLM-managed resources are removed. Check AWS or retry Shut down; resources from older runs may need their saved state.",
                      canStart=False, canStop=True, endpoint=None)
            return
        self._live_instance = False
        self._set("error" if self._action_error else "stopped",
                  self._action_error or "AWS confirmed no GLM-managed instances, disks, security groups, or SSH keys in us-east-1.",
                  canStart=True, canStop=False, endpoint=None, elapsedSeconds=0,
                  instanceId=None, zone=None, hourlyUsd=None, expiresAt=None)
        if not self._startup_pending and not self._stop_pending:
            self._stop_requested.clear()
        self._shutting_since = None
        self._force_sent = False

    def _record_instance(self, state, instance):
        plan = state.get("plan", {})
        launch = _epoch(instance.get("LaunchTime"), state.get("created_epoch", time.time()))
        state["launch_epoch"] = launch
        self._run = state
        self._live_instance = True
        self._set(instanceId=instance["InstanceId"], zone=instance.get("Placement", {}).get("AvailabilityZone", plan.get("availability_zone")),
                  hourlyUsd=plan.get("estimated_total_usd_per_hour"), expiresAt=_iso(launch + 3600),
                  canStart=False, canStop=not self._stop_requested.is_set())

    def _reconcile(self):
        inventory = self._inventory_resources()
        local = self._read_state(verify_account=False)
        if local is None:
            self._assert_single_run(None, inventory["instances"])
            self._stopped()
            return
        state = self._read_state()
        self._run = state
        self._assert_single_run(state, inventory["instances"])
        instance = deployment.discover_instance(self.args, state)
        if instance is None or instance["State"]["Name"] == "terminated":
            self._stop_tunnel()
            if not state.get("cleaned"):
                self._set("stopping", "GPU terminated. Removing its disk, security group, and SSH key…", canStart=False, canStop=True, endpoint=None)
                self._mutate(deployment.cleanup, self.args)
                state = self._read_state()
                self._run = state
            if not self._clean_resources_absent(state):
                # Deletion acknowledgments are not proof that resources are gone.
                self._set("stopping", "Waiting for AWS to confirm resource removal…", canStart=False, canStop=True, endpoint=None)
                self._mutate(deployment.cleanup, self.args)
                return
            if self._snapshot["resourceUsage"] == "unknown":
                self._inventory_resources()
            self._confirmed_clean_run = state["run_id"]
            self._clean_checked_epoch = time.monotonic()
            self._stopped()
            return
        self._record_instance(state, instance)
        instance_state = instance["State"]["Name"]
        if state.get("cleaned"):
            # EC2 discovery is eventually consistent. A lost launch response
            # can become visible after an earlier cleanup saw no instance.
            state["cleaned"] = False
            state["cleanup_reopened_epoch"] = time.time()
            deployment.save(self.args.state, state)
            self._confirmed_clean_run = None
            self._stop_requested.set()
            if instance_state != "shutting-down":
                self._mutate(deployment.terminate, self.args, state)
            self._set("stopping", "AWS revealed an earlier run after cleanup. Terminating that owned instance before any restart.",
                      canStart=False, canStop=True, endpoint=None)
            return
        if instance_state in {"shutting-down", "stopping", "stopped"} or self._stop_requested.is_set():
            self._stop_tunnel()
            self._set("stopping", "Waiting for AWS termination; cleanup will continue automatically…",
                      canStart=False, canStop=True, endpoint=None)
            self._shutting_since = self._shutting_since or time.time()
            if instance_state != "shutting-down":
                self._mutate(deployment.terminate, self.args, state)
            if instance_state == "shutting-down" and time.time() - self._shutting_since >= 240 and not self._force_sent:
                # discover_instance validated both the ID and ownership tags.
                self._mutate(deployment.aws, self.args, "ec2", "terminate-instances", "--instance-ids", instance["InstanceId"], "--force", "--skip-os-shutdown")
                self._force_sent = True
            return
        if time.time() >= state["launch_epoch"] + 3600:
            self._stop_requested.set()
            self._mutate(deployment.terminate, self.args, state)
            self._set("stopping", "The one-hour session limit was reached. Shutting down…", canStop=True, endpoint=None)
            return
        if instance_state != "running" or not instance.get("PublicIpAddress"):
            self._set("booting", "AWS is booting the GPU server…", endpoint=None)
            return
        self._ensure_tunnel(state, instance)
        probe_started = time.monotonic()
        probe = self._probe(state, instance)
        if probe is None:
            if (self._last_probe_error and "timed out" in self._last_probe_error.lower() and
                    (self._last_ssh_ingress_check is None or time.monotonic() - self._last_ssh_ingress_check >= 30)):
                self._last_ssh_ingress_check = time.monotonic()
                if deployment.refresh_ssh_ingress(self.args, state):
                    self._stop_tunnel()
                    self._set("booting", "Your public IP changed; refreshed the private SSH rule and reconnecting…", endpoint=None)
                    return
            self._set("booting", "Waiting for SSH and the server setup to become available…", endpoint=None)
            return
        health = probe.get("health") or {}
        if probe.get("modelFailed"):
            self._stop_requested.set()
            self._action_error = "The model service failed during startup. The AWS server is being shut down; recent setup details were saved locally."
            self._mutate(deployment.terminate, self.args, state)
            raise ControllerError(self._action_error)
        ready = health.get("status") == "ok"
        if ready and not all(probe.get(key) for key in ("expiryActive", "expiryConfigured", "idleActive")):
            self._stop_requested.set()
            self._mutate(deployment.terminate, self.args, state)
            self._action_error = "The model became ready without both verified shutdown safeguards. The instance is being terminated."
            raise ControllerError(self._action_error)
        if ready and self._tunnel_healthy():
            self._ready_epoch = probe_started
            self._set("ready", "GLM is ready. Streaming and tools run through your local harness.", endpoint="http://127.0.0.1:" + str(self._port))
            self._save_control(state)
            return
        shards = probe.get("shards") or []
        downloaded = sum(item.get("bytes", 0) for item in shards)
        expected = sum(item.get("expected", 0) for item in shards)
        if expected and not all(item.get("complete") for item in shards):
            detail = "Downloading pinned model shards: {:.1f} / {:.1f} GB; CUDA builds in parallel.".format(downloaded / 1e9, expected / 1e9)
        elif probe.get("modelActive"):
            detail = "Loading both model shards onto the GPU…"
        else:
            detail = "Model download is complete; finishing the CUDA build and server setup…"
        self._set("loading", detail, endpoint=None)
        for line in probe.get("logs", []):
            cleaned = re.sub(r"[\x00-\x1f\x7f]", " ", str(line))[:250]
            if cleaned and (not self._logs or cleaned != self._logs[-1]):
                with self._mutex:
                    self._logs.append(cleaned)

    def _probe(self, state, instance):
        try:
            result = subprocess.run(deployment.ssh_command(self.args, state, instance) + [REMOTE_PROBE],
                                    stdin=subprocess.DEVNULL, text=True, capture_output=True, timeout=30)
        except subprocess.TimeoutExpired:
            self._last_probe_error = "SSH probe timed out"
            return None
        if result.returncode:
            self._last_probe_error = result.stderr[-500:]
            return None
        self._last_probe_error = None
        if len(result.stdout) > 32768:
            raise ControllerError("The remote readiness probe exceeded its output limit.")
        try:
            data = json.loads(result.stdout)
        except ValueError:
            return None
        if not isinstance(data, dict):
            return None
        deployment.save(self.directory / ("router-" + state["run_id"][:12] + "-progress.json"),
                        {"observedAt": _iso(time.time()), "runId": state["run_id"], "probe": data})
        return data

    def _ensure_tunnel(self, state, instance):
        if self._tunnel is not None and self._tunnel.poll() is None:
            return
        self._stop_tunnel()
        self._control_socket = self.directory / ("router-" + state["run_id"][:12] + ".sock")
        # Recover only our private control socket after an interrupted bridge.
        # Never signal a PID from a state file or an unrelated localhost listener.
        if self._control_socket.exists():
            subprocess.run(deployment.ssh_command(self.args, state, instance)[:-1] +
                           ["-S", str(self._control_socket), "-O", "exit", "ubuntu@" + instance["PublicIpAddress"]],
                           capture_output=True, timeout=15)
            if self._control_socket.exists():
                self._control_socket.unlink()
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            self._port = sock.getsockname()[1]
        command = deployment.ssh_command(self.args, state, instance)
        command[1:1] = ["-NT", "-M", "-S", str(self._control_socket), "-o", "ExitOnForwardFailure=yes",
                       "-L", "127.0.0.1:{}:127.0.0.1:8080".format(self._port)]
        path = self.directory / ("router-" + state["run_id"][:12] + "-ssh.log")
        self._tunnel_log = path.open("ab")
        os.chmod(path, 0o600)
        self._tunnel = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=self._tunnel_log,
                                        stderr=self._tunnel_log, start_new_session=True)
        self._save_control(state)

    def _save_control(self, state):
        deployment.save(self.control_path, {
            "owner": deployment.OWNER, "run_id": state["run_id"],
            "tunnel_pid": self._tunnel.pid if self._tunnel else None,
            "port": self._port, "control_socket": str(self._control_socket) if self._control_socket else None,
            "updated_epoch": time.time(),
        })

    def _tunnel_healthy(self):
        if self._tunnel is None or self._tunnel.poll() is not None:
            return False
        try:
            opener = request.build_opener(request.ProxyHandler({}))
            with opener.open("http://127.0.0.1:{}/health".format(self._port), timeout=3) as response:
                data = json.loads(response.read(4096))
            return data.get("status") == "ok" and self._tunnel.poll() is None
        except Exception:
            return False

    def _stop_tunnel(self):
        process, self._tunnel = self._tunnel, None
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        if self._tunnel_log:
            self._tunnel_log.close()
            self._tunnel_log = None
        self._port = None

    def _monitor_loop(self):
        while not self._closed.is_set():
            if self._operation.acquire(blocking=False):
                with self._mutex:
                    self._refreshing = True
                try:
                    self._reconcile()
                except Exception as error:
                    self._error(error)
                finally:
                    with self._mutex:
                        self._refreshing = False
                    self._operation.release()
            self._closed.wait(8 if self.snapshot()["phase"] not in {"ready", "stopped"} else 20)

    def close(self, continue_cleanup=False):
        self._closed.set()
        if continue_cleanup:
            self._stop_requested.set()
        # The original helper can have an AWS request in flight. Let its saved
        # state and cancellation-aware cleanup finish before releasing ownership.
        with self._operation:
            self._stop_tunnel()
            if continue_cleanup:
                local = self._read_state(verify_account=False)
                if local and (not local.get("cleaned") or self.snapshot()["phase"] != "stopped"):
                    self._detach_cleanup()
        if self._lock_file:
            fcntl.flock(self._lock_file, fcntl.LOCK_UN)
            self._lock_file.close()
            self._lock_file = None

    def _detach_cleanup(self):
        path = self.directory / "router-desk-cleanup.log"
        with path.open("ab") as log:
            os.chmod(path, 0o600)
            subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), "--cleanup-only"],
                             stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True,
                             close_fds=True)


def cleanup_continuation():
    deadline = time.monotonic() + 15 * 60
    controller = None
    while controller is None and time.monotonic() < deadline:
        try:
            controller = Controller(monitor=False)
        except ControllerError:
            time.sleep(2)
    if controller is None:
        return 1
    controller._stop_requested.set()
    try:
        while time.monotonic() < deadline:
            try:
                with controller._operation:
                    controller._stop_job()
                if controller.snapshot()["phase"] == "stopped":
                    return 0
            except Exception as error:
                controller._error(error)
            time.sleep(10)
        controller._error(ControllerError("Cleanup could not be confirmed within fifteen minutes. Reopen Router Desk and use Shut down to retry."))
        return 1
    finally:
        controller.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cleanup-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    protocol = sys.stdout
    # Deployment helper diagnostics must never corrupt the JSON-lines protocol.
    sys.stdout = sys.stderr
    if args.cleanup_only:
        return cleanup_continuation()
    controller = Controller()
    try:
        while True:
            line = sys.stdin.readline(MAX_LINE + 1)
            if not line:
                break
            identifier = None
            try:
                if len(line) > MAX_LINE:
                    raise ControllerError("Control request exceeded the size limit.")
                payload = json.loads(line)
                if not isinstance(payload, dict):
                    raise ControllerError("Control request must be an object.")
                identifier = payload.get("id")
                if not isinstance(identifier, str) or not identifier or len(identifier) > 200:
                    raise ControllerError("Control request needs a bounded string ID.")
                method = payload.get("method")
                if method == "status":
                    params = payload.get("params", {})
                    if not isinstance(params, dict) or type(params.get("refresh", False)) is not bool:
                        raise ControllerError("Status params.refresh must be a boolean.")
                    data = controller.status(refresh=params.get("refresh", False))
                elif method == "start":
                    data = controller.start()
                elif method in {"stop", "shutdown"}:
                    data = controller.stop()
                else:
                    raise ControllerError("Unknown AWS control method.")
                print(json.dumps({"id": identifier, "event": "result", "data": data}), file=protocol, flush=True)
                if method == "shutdown":
                    break
            except (ValueError, ControllerError, OSError) as error:
                print(json.dumps({"id": identifier, "event": "error", "error": str(error)[:1500]}), file=protocol, flush=True)
    finally:
        # Node/Electron may already have closed its stderr pipe. Cleanup logging
        # belongs to a file so that a closed UI cannot interrupt AWS cleanup.
        with (DIRECTORY / "router-desk-exit.log").open("a") as log:
            os.chmod(log.name, 0o600)
            sys.stdout = sys.stderr = log
            controller.close(continue_cleanup=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
