"""Fit/serve adapter for LightGBM's native pandas categorical support."""


def category_frame(features, *, categorical):
    # LightGBM stores the fitted pandas categories and aligns later frames to those
    # levels. New levels become missing, which the fitted tree handles explicitly.
    return features.astype({name: "category" for name in categorical})
