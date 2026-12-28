from sightline.shelf.fieldwork import summarize


def test_comparison_pools_people_across_randomized_layouts():
    products = [{"id": "target", "brand": "Oak"}, {"id": "other", "brand": "Elm"}]

    def row(layout, arm, selected):
        return (
            layout,
            {
                "experiment": "sample",
                "arm": arm,
                "target": "target",
                "products": products,
            },
            selected,
            100,
            "",
        )

    rows = [
        row("a", "original", "target"),
        row("b", "original", "other"),
        row("c", "redesign", "target"),
        row("d", "redesign", "target"),
        row("d", "redesign", "other"),
    ]
    (result,) = summarize(rows)["comparisons"]
    assert result["completed_by_arm"] == {"original": 2, "redesign": 3}
    assert abs(result["correct_selection_difference"] - (2 / 3 - 1 / 2)) < 1e-10


def test_one_completion_per_arm_is_inconclusive():
    base = dict(
        experiment="exp",
        target="t",
        products=[{"id": "t", "brand": "Oak"}, {"id": "c", "brand": "Pine"}],
    )
    rows = [
        ("a", dict(base, arm="original"), "c", 100, "Oak"),
        ("b", dict(base, arm="redesign"), "t", 200, "Pine"),
    ]
    report = summarize(rows)
    (result,) = report["comparisons"]
    assert result["correct_selection_difference"] == 1
    assert result["newcombe_95"][0] < 0 and result["newcombe_95"][1] == 1
    assert report["revisions"][0]["median_correct_search_ms"] is None
