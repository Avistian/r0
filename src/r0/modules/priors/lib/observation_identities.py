"""Version-preserving identities for observed tasks and optional stage receipts."""

from typing import Any

from r0.modules.priors.lib.representatives import record_fingerprint


def observation_identities(record: dict[str, Any]) -> tuple[str, str]:
    if "sampling" in record:
        from r0.modules.priors.lib.observation_sampling_custody import unsampled_observation_record

        base_source, base_episode = observation_identities(unsampled_observation_record(record))
        source = record_fingerprint((base_source, record["sampling"]))
        return "observed-" + source, "observed-" + record_fingerprint((base_episode, source))
    if "confounding" in record:
        base_source, base_episode = observation_identities(
            {k: v for k, v in record.items() if k != "confounding"}
        )
        source = record_fingerprint((base_source, record["confounding"]))
        return "observed-" + source, "observed-" + record_fingerprint((base_episode, source))
    if "query_shift" in record:
        base_source, base_episode = observation_identities(
            {k: v for k, v in record.items() if k != "query_shift"}
        )
        source = record_fingerprint((base_source, record["query_shift"]))
        return "observed-" + source, "observed-" + record_fingerprint((base_episode, source))
    if "imputation" in record:
        base_source, base_episode = observation_identities(
            {k: v for k, v in record.items() if k != "imputation"}
        )
        source = record_fingerprint((base_source, record["imputation"]))
        return "observed-" + source, "observed-" + record_fingerprint((base_episode, source))
    if "moments" in record:
        base_source, base_episode = observation_identities(
            {k: v for k, v in record.items() if k != "moments"}
        )
        source = record_fingerprint((base_source, record["moments"]))
        return "observed-" + source, "observed-" + record_fingerprint((base_episode, source))
    if "target_transform" in record:
        base_source, base_episode = observation_identities(
            {k: v for k, v in record.items() if k != "target_transform"}
        )
        source = record_fingerprint((base_source, record["target_transform"]))
        return "observed-" + source, "observed-" + record_fingerprint((base_episode, source))
    if "target_noise" in record:
        base_source, base_episode = observation_identities(
            {k: v for k, v in record.items() if k != "target_noise"}
        )
        source = record_fingerprint((base_source, record["target_noise"]))
        return "observed-" + source, "observed-" + record_fingerprint((base_episode, source))
    if "encoding" in record:
        source = record_fingerprint(
            (
                record["source_task_id"],
                record["plan"],
                record["seed"],
                record.get("measurement"),
                record["encoding"],
            )
        )
        episode = record_fingerprint((record["episode_id"], source, record["binding"]))
        return "observed-" + source, "observed-" + episode
    if "measurement" in record:
        source = record_fingerprint(
            (
                record["source_task_id"],
                record["plan"],
                record["seed"],
                record["measurement"]["stages"],
            )
        )
        episode = record_fingerprint(
            (record["episode_id"], source, record["binding"], record["measurement"]["binding"])
        )
        return "observed-" + source, "observed-" + episode
    source = record_fingerprint((record["source_task_id"], record["plan"], record["seed"]))
    episode = record_fingerprint((record["episode_id"], source, record["binding"]))
    return "observed-" + source, "observed-" + episode
