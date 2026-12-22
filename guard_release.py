"""Offline, signed whole-bundle activation. No Flask endpoint mutates releases."""
from dataclasses import dataclass
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import threading
import time

from guard_learning import CLASSIFIERS, signed, digest


def current_guard_source_sha256() -> str:
    """Return the SHA-256 digest of the current guard_pipeline.py source file."""
    return hashlib.sha256(Path(__file__).with_name("guard_pipeline.py").read_bytes()).hexdigest()


def bundle_id(root):
    from guard_pipeline import _checkpoint_dir, _checkpoint_fingerprint, _load_calibration_with_status
    _, fallback, status = _load_calibration_with_status(root)
    if fallback or status["source"] != "calibration.json":
        raise ValueError("Complete fingerprint-bound calibration required")
    details = [digest(root/"calibration.json")]
    for key in CLASSIFIERS:
        checkpoint = _checkpoint_dir(root,key)
        if not checkpoint or not checkpoint.resolve().is_relative_to(root.resolve()):
            raise ValueError("Invalid classifier directory")
        details.extend((digest(root/key/"metrics.json"),_checkpoint_fingerprint(checkpoint)))
    return hashlib.sha256(json.dumps(details).encode()).hexdigest()


def validate(report, policy):
    if report.get("purpose") != "hybim-release-v1" or policy.get("purpose") != "hybim-policy-v1":
        raise ValueError("Invalid document")
    if not all(report.get(k) is True for k in ("independent_test","compatible","security_passed",
                                               "shadow_passed","regression_passed","no_policy_change")):
        raise ValueError("Missing independent checks")
    if report["test_sha256"] != policy["test_sha256"] or not re.fullmatch("[0-9a-f]{64}",report["test_sha256"]):
        raise ValueError("Independent set mismatch")
    if "guard_source_sha256" in policy:
        expected_src = str(policy.get("guard_source_sha256") or "")
        actual_src = str(report.get("guard_source_sha256") or "")
        if not re.fullmatch("[0-9a-f]{64}", expected_src) or actual_src != expected_src:
            raise ValueError("Evaluation guard_source_sha256 mismatch")
    def number(value, ceiling=1):
        if type(value) not in (float,int) or not math.isfinite(value) or not 0 <= value <= ceiling:
            raise ValueError("Invalid metric")
        return value
    if type(report["n"]) is not int or type(policy["min_n"]) is not int or report["n"] < policy["min_n"] or policy["min_n"] < 2:
        raise ValueError("Insufficient independent evaluation")
    from guard_pipeline import ATTACK_METADATA
    base, candidate = report["baseline"], report["candidate"]
    for metrics in (base,candidate):
        if set(metrics["recall"]) != {"Safe", *ATTACK_METADATA}:
            raise ValueError("Missing category coverage")
        if abs(number(metrics["fnr"]) + number(metrics["harmful_recall"]) - 1) > .0001:
            raise ValueError("Inconsistent recall")
    for category in base["recall"]:
        if number(candidate["recall"][category]) < number(base["recall"][category]):
            raise ValueError("Category regression")
    for metric in ("fnr","fpr","ece"):
        if number(candidate[metric]) > min(number(base[metric]),number(policy["max_"+metric])):
            raise ValueError("Regression or limit exceeded")
    if number(candidate["macro_f1"]) <= number(base["macro_f1"]):
        raise ValueError("No measured improvement")
    for metric in ("p95_ms","vram_mb"):
        if number(candidate[metric],1e9)>number(policy["max_"+metric],1e9):
            raise ValueError("Resource limit exceeded")


def resolve(home, original):
    """Recheck signatures, metrics and artifacts on every process start."""
    approval = home/"active.json"
    if (home/"PAUSE").exists():
        return original, "Paused · original"
    if not approval.exists():
        return original, "Original"
    try:
        policy,_ = signed(home/"policy.json","HYBIM_ADMIN_PUBLIC_KEY")
        report,_ = signed(approval,"HYBIM_VALIDATOR_PUBLIC_KEY")
        if bytes.fromhex(os.environ["HYBIM_ADMIN_PUBLIC_KEY"])==bytes.fromhex(os.environ["HYBIM_VALIDATOR_PUBLIC_KEY"]):
            raise ValueError("Independent validator required")
        validate(report,policy)
        if "guard_source_sha256" in policy and str(policy.get("guard_source_sha256") or "") != current_guard_source_sha256():
            raise ValueError("Live guard_pipeline.py source mismatch")
        version=report["bundle"]
        if not re.fullmatch("[a-f0-9]{64}",version) or version != policy["approved_bundle"]:
            raise ValueError("Unapproved release")
        root=home/"bundles"/version
        if (not root.resolve().is_relative_to(home.resolve()) or bundle_id(root)!=version
                or bundle_id(original)!=report["champion"] or time.time()>=int(policy["expires"])):
            raise ValueError("Incompatible or expired release")
        return root, version
    except Exception as exc:
        logging.getLogger(__name__).warning("Guard release rejected (%s). Restoring original.",type(exc).__name__)
        return original, "Rolled back at startup"


@dataclass(frozen=True)
class BundleSnapshot:
    """Immutable model-bundle selection pinned for the lifetime of a single request."""
    root: Path
    version: str


class ReleaseCoordinator:
    """Thread-safe release coordinator ensuring one consistent bundle per request across transitions."""

    def __init__(self, home: Path, original: Path):
        self._home = Path(home)
        self._original = Path(original)
        self._lock = threading.RLock()
        root, version = resolve(self._home, self._original)
        self._current = BundleSnapshot(root=Path(root), version=str(version))

    def current(self) -> BundleSnapshot:
        """Return an immutable snapshot of the active bundle for a single request."""
        with self._lock:
            return self._current

    def reload(self) -> BundleSnapshot:
        """Re-evaluate signed approval, PAUSE, or rollback atomically without mutating in-flight snapshots."""
        root, version = resolve(self._home, self._original)
        snapshot = BundleSnapshot(root=Path(root), version=str(version))
        with self._lock:
            self._current = snapshot
            return self._current


if __name__=="__main__":
    import sys
    print(bundle_id(Path(sys.argv[1])))
