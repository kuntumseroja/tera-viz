from dsi_command_center.core.models import Corridor, Segment


def test_corridor_throughput_is_minimum_across_segments():
    """A corridor moves no more than its thinnest link, even with several segments."""
    corridor = Corridor(
        id="multi_segment",
        name="Multi Segment Corridor",
        commodity="coal",
        asset_ids=["a", "b"],
        segments=[
            Segment(mode="road", throughput_tpd=5000.0, coordinates=[[0, 0], [1, 1]]),
            Segment(mode="rail", throughput_tpd=1200.0, coordinates=[[1, 1], [2, 2]]),
            Segment(mode="barge", throughput_tpd=9000.0, coordinates=[[2, 2], [3, 3]]),
        ],
    )
    assert corridor.throughput_tpd == 1200.0
