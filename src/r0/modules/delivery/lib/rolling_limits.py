"""Admission for finite rolling inventory reservations and complete batches."""


def validate_limits(
    *,
    datasets: int,
    source_revision: str,
    learner_identity: str,
    storage_bytes: int,
    dataset_bytes_upper: int,
    startup_datasets: int,
    batch_datasets: int,
    metadata_bytes: int,
) -> None:
    values = (
        storage_bytes,
        dataset_bytes_upper,
        startup_datasets,
        batch_datasets,
        metadata_bytes,
    )
    if any(type(value) is not int or value <= 0 for value in values):
        raise ValueError("rolling limits must be positive integers")
    if not source_revision or not learner_identity:
        raise ValueError("source and learner identities are required")
    if datasets % batch_datasets or startup_datasets % batch_datasets:
        raise ValueError("rolling inventory requires complete batches")
    if startup_datasets > datasets or startup_datasets < batch_datasets:
        raise ValueError("invalid startup inventory")
    if metadata_bytes + startup_datasets * dataset_bytes_upper > storage_bytes:
        raise ValueError("startup inventory exceeds storage allowance")
