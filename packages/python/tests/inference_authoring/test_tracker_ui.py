import pytest

from yoao_plugin_sdk import __version__, inference

# The integration suite also runs against the published package, not just this source tree.
pytestmark = pytest.mark.skipif(
    __version__.startswith("0.3."), reason="declarative SDK predates tracker UI authoring"
)


def test_tracker_ui_roundtrip():
    ui = inference.TrackerUi(
        label="点框追踪", correction_label="像素修正", correction_priority=20
    )
    assert inference.validate_tracker_ui({"sam2_video": ui}) == {
        "sam2_video": {
            "label": "点框追踪",
            "correction_label": "像素修正",
            "correction_priority": 20,
        }
    }


@pytest.mark.parametrize(
    "bad",
    [
        {"label": "注入\n名称"},
        {"label": " "},
        {"label": "追踪", "correction_priority": True},
        {"label": "追踪", "max_window_frames": 999},
        {"label": "追踪", "seed_modes": ["point"]},
    ],
)
def test_presentation_cannot_override_execution(bad):
    with pytest.raises(ValueError):
        inference.validate_tracker_ui({"sam2_video": bad})


def test_duplicate_variants_and_unknown_widgets_are_rejected():
    with pytest.raises(ValueError):
        inference.VariantAxis(
            key="size", title="尺寸", variants=[{"value": "t"}, {"value": "t"}]
        )
    with pytest.raises(ValueError):
        inference.ParamUi(widget="script")
