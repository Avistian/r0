"""Overflow-safe distances for frozen graph functions."""

import torch

_ELEMENTS = 1 << 20


def distance_parts(
    inputs: torch.Tensor, centers: torch.Tensor, p: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Positive norm mantissa/exponent, including distances beyond binary64 range."""
    # Each intermediate used to have shape (rows, centers, features). Tile
    # only independent axes so neither the reduction nor center order changes.
    if len(centers) > 1 and centers.numel() > _ELEMENTS:
        width = max(1, _ELEMENTS // centers.shape[-1])
        blocks = [
            distance_parts(inputs, centers[i : i + width], p) for i in range(0, len(centers), width)
        ]
        return torch.cat([m for m, _ in blocks], dim=1), torch.cat([e for _, e in blocks], dim=1)
    rows = max(1, min(4096, _ELEMENTS // max(1, centers.numel())))
    if len(inputs) > rows:
        blocks = [
            _distance_block(inputs[i : i + rows], centers, p) for i in range(0, len(inputs), rows)
        ]
        return torch.cat([m for m, _ in blocks]), torch.cat([e for _, e in blocks])
    return _distance_block(inputs, centers, p)


def _distance_block(
    inputs: torch.Tensor, centers: torch.Tensor, p: float
) -> tuple[torch.Tensor, torch.Tensor]:
    difference = inputs[:, None, :] - centers[None, :, :]
    overflow = ~torch.isfinite(difference).all(dim=-1, keepdim=True)
    if torch.any(overflow):
        half = inputs[:, None, :] / 2 - centers[None, :, :] / 2
        difference = torch.where(overflow, half, difference)
    absolute = difference.abs()
    largest = absolute.max(dim=-1).values
    largest_mantissa, exponent = torch.frexp(largest)
    # Ordinary representable powers use the direct expression. Rescale
    # only when some pair would overflow or lose a nonzero coordinate.
    powers = absolute**p
    direct = powers.sum(dim=-1) ** (1 / p)
    direct_valid = torch.isfinite(direct) & ~((powers == 0) & (absolute != 0)).any(dim=-1)
    direct_mantissa, direct_exponent = torch.frexp(direct)
    one_axis = torch.count_nonzero(absolute, dim=-1) <= 1
    if torch.all(direct_valid):
        chosen = torch.where(one_axis, exponent, direct_exponent)
        return torch.where(one_axis, largest_mantissa, direct_mantissa), chosen + overflow.squeeze(
            -1
        ).int()
    coordinates, coordinate_exponents = torch.frexp(absolute)
    # Power-of-two scaling is exact, unlike division by each pair's maximum,
    # which can give unequal rounded norms to exact ties such as (15,0)/(13,2).
    relative_exponents = torch.where(absolute == 0, 0, coordinate_exponents - exponent[..., None])
    scaled = torch.ldexp(coordinates, relative_exponents)
    norm = (scaled**p).sum(dim=-1) ** (1 / p)
    mantissa, adjustment = torch.frexp(norm)
    scaled_exponent = exponent + adjustment
    # Preserve the direct equation's rounding when its powers and result are
    # representable. Rescaling ordinary fractional powers can introduce false
    # inequalities, e.g. sqrt(64) == sqrt(9) + sqrt(25).
    mantissa = torch.where(direct_valid, direct_mantissa, mantissa)
    exponent = torch.where(direct_valid, direct_exponent, scaled_exponent)
    # A distance along one axis is its absolute coordinate for every p. Avoid
    # a needless pow/root round trip that can erase a one-ULP difference.
    mantissa = torch.where(one_axis, largest_mantissa, mantissa)
    largest_exponent = torch.frexp(largest)[1]
    exponent = torch.where(one_axis, largest_exponent, exponent)
    exponent = exponent + overflow.squeeze(-1).to(exponent.dtype)
    return mantissa, exponent
