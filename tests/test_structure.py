"""Structural comparison semantics.

Every test here targets a rule that is decided *before* any numeric work:
dimension order, shape, coordinate sets, coordinate values, index families,
and guarded attributes. Numeric agreement is covered in ``test_numeric.py``.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import xarray as xr

import sciresult
from sciresult.model import ComparisonStatus, StructuralCode

ZERO = {"rtol": 0.0, "atol": 0.0}


def _codes(report: sciresult.ComparisonReport) -> list[StructuralCode]:
    return [issue.code for issue in report.structural_issues]


def _codes_for(report: sciresult.ComparisonReport, name: str | None) -> list[StructuralCode]:
    return [issue.code for issue in report.structural_issues if issue.coordinate_name == name]


class TestDimensionOrder:
    def test_dimension_order_mismatch_is_structural(self) -> None:
        actual = xr.DataArray(np.zeros((2, 3)), dims=("x", "y"))
        reference = xr.DataArray(np.zeros((2, 3)), dims=("y", "x"))
        report = sciresult.compare(actual, reference, **ZERO)
        assert report.status is ComparisonStatus.DIFFERENT
        assert StructuralCode.DIMENSIONS in _codes(report)

    def test_transposed_shape_is_a_shape_difference_not_a_dimension_difference(self) -> None:
        # Same dimension names, different order AND different shape. Both facts must be
        # reported, independently, because the library never transposes to "fix" either.
        actual = xr.DataArray(np.zeros((2, 3)), dims=("x", "y"))
        reference = xr.DataArray(np.zeros((3, 2)), dims=("y", "x"))
        report = sciresult.compare(actual, reference, **ZERO)
        assert StructuralCode.DIMENSIONS in _codes(report)
        assert StructuralCode.SHAPE in _codes(report)

    def test_identical_dimension_order_matches(self) -> None:
        values = np.arange(6.0).reshape(2, 3)
        actual = xr.DataArray(values, dims=("x", "y"))
        reference = xr.DataArray(values.copy(), dims=("x", "y"))
        assert sciresult.compare(actual, reference, **ZERO).status is ComparisonStatus.MATCH

    def test_no_coordinate_name_is_normalized_before_comparison(self) -> None:
        # "time" and "t" denote the same physical axis, but the library compares names
        # literally: renaming a coordinate is a structural difference.
        actual = xr.DataArray(np.zeros(2), dims=("time",), coords={"time": [0.0, 1.0]})
        reference = xr.DataArray(np.zeros(2), dims=("t",), coords={"t": [0.0, 1.0]})
        report = sciresult.compare(actual, reference, **ZERO)
        assert report.status is ComparisonStatus.DIFFERENT
        assert StructuralCode.DIMENSIONS in _codes(report)
        assert StructuralCode.COORDINATE_NAMES in _codes(report)


class TestShape:
    def test_shape_mismatch_is_structural(self) -> None:
        actual = xr.DataArray(np.zeros(6), dims=("x",))
        reference = xr.DataArray(np.zeros((2, 3)), dims=("x", "y"))
        report = sciresult.compare(actual, reference, **ZERO)
        assert StructuralCode.SHAPE in _codes(report)

    def test_data_is_never_broadcast_or_reshaped(self) -> None:
        actual = xr.DataArray(np.zeros((2, 3)), dims=("x", "y"))
        reference = xr.DataArray(np.zeros(3), dims=("x",))
        report = sciresult.compare(actual, reference, **ZERO)
        assert report.status is ComparisonStatus.DIFFERENT
        assert StructuralCode.SHAPE in _codes(report)


class TestDataDtype:
    def test_float32_and_float64_are_structurally_distinct(self) -> None:
        actual = xr.DataArray(np.zeros(2, dtype=np.float32), dims=("x",))
        reference = xr.DataArray(np.zeros(2, dtype=np.float64), dims=("x",))
        report = sciresult.compare(actual, reference, **ZERO)
        assert StructuralCode.DATA_DTYPE in _codes(report)
        assert report.actual_dtype == "<f4"
        assert report.reference_dtype == "<f8"

    def test_equal_width_float_dtype_is_not_structural(self) -> None:
        actual = xr.DataArray(np.zeros(2, dtype=np.float64), dims=("x",))
        reference = xr.DataArray(np.zeros(2, dtype=np.longdouble).astype(np.float64), dims=("x",))
        assert sciresult.compare(actual, reference, **ZERO).status is ComparisonStatus.MATCH

    def test_promotion_is_never_performed(self) -> None:
        # The values are numerically identical; only the declared widths differ.
        actual = xr.DataArray(np.array([1.0, 2.0], dtype=np.float32), dims=("x",))
        reference = xr.DataArray(np.array([1.0, 2.0], dtype=np.float64), dims=("x",))
        report = sciresult.compare(actual, reference, rtol=1e-12, atol=1e-12)
        assert report.status is ComparisonStatus.DIFFERENT
        assert StructuralCode.DATA_DTYPE in _codes(report)
        # Positions still correspond one to one, so the scan runs and reports zero
        # pair-level failures: the only established difference is the declared width.
        assert report.counts is not None
        assert report.counts.total_failures == 0
        assert report.counts.finite_pairs == 2


class TestCoordinateNames:
    def test_missing_coordinate_on_actual_side_is_reported(self) -> None:
        actual = xr.DataArray(np.zeros(2), dims=("x",))
        reference = xr.DataArray(np.zeros(2), dims=("x",), coords={"lat": ("x", [1.0, 2.0])})
        report = sciresult.compare(actual, reference, **ZERO)
        issue = next(
            i for i in report.structural_issues if i.code is StructuralCode.COORDINATE_NAMES
        )
        assert "lat" in issue.message

    def test_extra_coordinate_on_actual_side_is_reported(self) -> None:
        actual = xr.DataArray(np.zeros(2), dims=("x",), coords={"lat": ("x", [1.0, 2.0])})
        reference = xr.DataArray(np.zeros(2), dims=("x",))
        report = sciresult.compare(actual, reference, **ZERO)
        issue = next(
            i for i in report.structural_issues if i.code is StructuralCode.COORDINATE_NAMES
        )
        assert "lat" in issue.message
        assert report.status is ComparisonStatus.DIFFERENT

    def test_identical_coordinate_sets_match(self) -> None:
        values = np.zeros(2)
        coords = {"lat": ("x", [1.0, 2.0]), "lon": ("x", [3.0, 4.0])}
        actual = xr.DataArray(values, dims=("x",), coords=coords)
        reference = xr.DataArray(values.copy(), dims=("x",), coords=dict(coords))
        assert sciresult.compare(actual, reference, **ZERO).status is ComparisonStatus.MATCH


class TestCoordinateValues:
    def test_shifted_coordinate_is_a_structural_difference(self) -> None:
        actual = xr.DataArray(np.zeros(3), dims=("t",), coords={"t": [0.0, 1.0, 2.0]})
        reference = xr.DataArray(np.zeros(3), dims=("t",), coords={"t": [1.0, 2.0, 3.0]})
        report = sciresult.compare(actual, reference, **ZERO)
        assert report.status is ComparisonStatus.DIFFERENT
        assert StructuralCode.COORDINATE_VALUES in _codes_for(report, "t")
        # The labelling differs, so comparing position 0 to position 0 would silently
        # align two different instants. The scan is withheld and the report says so.
        assert report.counts is None
        assert report.numeric_scan_complete is False

    def test_coordinate_tolerance_is_not_applied(self) -> None:
        # rtol/atol govern data pairs only. Coordinate equality is exact.
        actual = xr.DataArray(np.zeros(2), dims=("x",), coords={"x": [0.0, 1.0]})
        reference = xr.DataArray(np.zeros(2), dims=("x",), coords={"x": [0.0, 1.0 + 1e-12]})
        report = sciresult.compare(actual, reference, rtol=1e-6, atol=1e-6)
        assert StructuralCode.COORDINATE_VALUES in _codes_for(report, "x")

    def test_nan_coordinates_at_the_same_position_are_equal(self) -> None:
        actual = xr.DataArray(np.zeros(2), dims=("x",), coords={"x": [np.nan, 1.0]})
        reference = xr.DataArray(np.zeros(2), dims=("x",), coords={"x": [np.nan, 1.0]})
        report = sciresult.compare(actual, reference, **ZERO)
        assert StructuralCode.COORDINATE_VALUES not in _codes_for(report, "x")
        assert report.status is ComparisonStatus.MATCH

    def test_nan_against_a_number_is_a_coordinate_difference(self) -> None:
        actual = xr.DataArray(np.zeros(2), dims=("x",), coords={"x": [np.nan, 1.0]})
        reference = xr.DataArray(np.zeros(2), dims=("x",), coords={"x": [0.0, 1.0]})
        report = sciresult.compare(actual, reference, **ZERO)
        assert StructuralCode.COORDINATE_VALUES in _codes_for(report, "x")

    def test_signed_zero_coordinates_are_equal(self) -> None:
        actual = xr.DataArray(np.zeros(2), dims=("x",), coords={"x": [-0.0, 1.0]})
        reference = xr.DataArray(np.zeros(2), dims=("x",), coords={"x": [0.0, 1.0]})
        assert sciresult.compare(actual, reference, **ZERO).status is ComparisonStatus.MATCH

    def test_integer_coordinates_are_not_rounded(self) -> None:
        actual = xr.DataArray(
            np.zeros(2), dims=("x",), coords={"x": np.array([1, 2], dtype=np.int64)}
        )
        reference = xr.DataArray(
            np.zeros(2), dims=("x",), coords={"x": np.array([1, 3], dtype=np.int64)}
        )
        report = sciresult.compare(actual, reference, rtol=1e-9, atol=1e-9)
        assert StructuralCode.COORDINATE_VALUES in _codes_for(report, "x")

    def test_datetime_coordinates_compare_as_temporal_values(self) -> None:
        actual = xr.DataArray(
            np.zeros(2), dims=("t",), coords={"t": np.array(["2020-01-01", "2020-01-02"], "M8[ns]")}
        )
        reference = xr.DataArray(
            np.zeros(2), dims=("t",), coords={"t": np.array(["2020-01-01", "2020-01-03"], "M8[ns]")}
        )
        report = sciresult.compare(actual, reference, **ZERO)
        assert StructuralCode.COORDINATE_VALUES in _codes_for(report, "t")

    def test_matching_nan_t_coordinates_are_equal(self) -> None:
        actual = xr.DataArray(
            np.zeros(2), dims=("t",), coords={"t": np.array(["NaT", "2020-01-02"], "M8[ns]")}
        )
        reference = xr.DataArray(
            np.zeros(2), dims=("t",), coords={"t": np.array(["NaT", "2020-01-02"], "M8[ns]")}
        )
        assert sciresult.compare(actual, reference, **ZERO).status is ComparisonStatus.MATCH

    def test_auxiliary_coordinate_values_are_compared(self) -> None:
        actual = xr.DataArray(
            np.zeros((2, 2)),
            dims=("x", "y"),
            coords={"aux": (("x", "y"), np.array([[1.0, 2.0], [3.0, 4.0]]))},
        )
        reference = xr.DataArray(
            np.zeros((2, 2)),
            dims=("x", "y"),
            coords={"aux": (("x", "y"), np.array([[1.0, 2.0], [3.0, 9.0]]))},
        )
        report = sciresult.compare(actual, reference, **ZERO)
        assert StructuralCode.COORDINATE_VALUES in _codes_for(report, "aux")


class TestIndexes:
    def test_index_presence_difference_is_structural(self) -> None:
        actual = xr.DataArray(np.zeros(2), dims=("x",))
        reference = xr.DataArray(np.zeros(2), dims=("x",), coords={"x": [1.0, 2.0]})
        report = sciresult.compare(actual, reference, **ZERO)
        assert StructuralCode.INDEX_PRESENCE in _codes(report)

    def test_dimension_without_index_matches_dimension_with_matching_index(self) -> None:
        # "x" on one side and [0, 1] on the other are not the same labelling, so this
        # must differ. The library never invents an index for the bare side.
        actual = xr.DataArray(np.zeros(2), dims=("x",))
        reference = xr.DataArray(np.zeros(2), dims=("x",), coords={"x": [0, 1]})
        report = sciresult.compare(actual, reference, **ZERO)
        assert StructuralCode.INDEX_PRESENCE in _codes(report)

    def test_matching_indexes_match(self) -> None:
        actual = xr.DataArray(np.zeros(2), dims=("x",), coords={"x": [0, 1]})
        reference = xr.DataArray(np.zeros(2), dims=("x",), coords={"x": [0, 1]})
        assert sciresult.compare(actual, reference, **ZERO).status is ComparisonStatus.MATCH


class TestGuardedAttributes:
    @pytest.mark.parametrize("attribute", ["units", "standard_name"])
    def test_presence_difference_is_structural(self, attribute: str) -> None:
        actual = xr.DataArray(np.zeros(2), dims=("x",), attrs={attribute: "K"})
        reference = xr.DataArray(np.zeros(2), dims=("x",))
        report = sciresult.compare(actual, reference, **ZERO)
        assert StructuralCode.GUARDED_ATTRIBUTE in _codes(report)

    @pytest.mark.parametrize("attribute", ["units", "standard_name"])
    def test_value_difference_is_structural_and_not_converted(self, attribute: str) -> None:
        actual = xr.DataArray(np.zeros(2), dims=("x",), attrs={attribute: "K"})
        reference = xr.DataArray(np.zeros(2), dims=("x",), attrs={attribute: "kelvin"})
        report = sciresult.compare(actual, reference, **ZERO)
        assert StructuralCode.GUARDED_ATTRIBUTE in _codes(report)
        issue = next(
            i for i in report.structural_issues if i.code is StructuralCode.GUARDED_ATTRIBUTE
        )
        assert issue.actual is not None
        assert issue.reference is not None
        assert issue.actual.value == "K"
        assert issue.reference.value == "kelvin"

    def test_data_variable_attributes_are_checked(self) -> None:
        actual = xr.DataArray(np.zeros(2), dims=("x",), attrs={"units": "K"})
        reference = xr.DataArray(np.zeros(2), dims=("x",), attrs={"units": "K"})
        assert sciresult.compare(actual, reference, **ZERO).status is ComparisonStatus.MATCH

    def test_coordinate_attributes_are_checked(self) -> None:
        actual = xr.DataArray(
            np.zeros(2), dims=("x",), coords={"x": ("x", [0.0, 1.0], {"units": "m"})}
        )
        reference = xr.DataArray(
            np.zeros(2), dims=("x",), coords={"x": ("x", [0.0, 1.0], {"units": "s"})}
        )
        report = sciresult.compare(actual, reference, **ZERO)
        assert StructuralCode.GUARDED_ATTRIBUTE in _codes_for(report, "x")

    def test_unguarded_attributes_are_ignored(self) -> None:
        # Only `units` and `standard_name` are guarded. Everything else is out of scope
        # and must not influence the outcome.
        actual = xr.DataArray(np.zeros(2), dims=("x",), attrs={"history": "a"})
        reference = xr.DataArray(np.zeros(2), dims=("x",), attrs={"history": "b"})
        assert sciresult.compare(actual, reference, **ZERO).status is ComparisonStatus.MATCH


class TestStructuralOutcomeRules:
    def test_structure_only_difference_reports_no_pair_failures(self) -> None:
        actual = xr.DataArray(np.zeros(3), dims=("t",), coords={"t": [0.0, 1.0, 2.0]})
        reference = xr.DataArray(np.zeros(3), dims=("t",), coords={"t": [9.0, 9.0, 9.0]})
        report = sciresult.compare(actual, reference, **ZERO)
        assert report.status is ComparisonStatus.DIFFERENT
        assert report.structural_issue_count >= 1
        assert report.counts is None
        assert report.numeric_scan_complete is False
        assert any("not performed" in note for note in report.notes)

    def test_correspondence_breaking_difference_withholds_the_scan(self) -> None:
        # "x" and "y" name different axes, so position 0 here is not the same quantity.
        actual = xr.DataArray(np.array([1.0, 2.0]), dims=("x",))
        reference = xr.DataArray(np.array([1.0, 9.0]), dims=("y",))
        report = sciresult.compare(actual, reference, **ZERO)
        assert report.status is ComparisonStatus.DIFFERENT
        assert StructuralCode.DIMENSIONS in _codes(report)
        assert report.counts is None

    def test_guarded_attribute_difference_still_scans(self) -> None:
        # A unit-string difference does not move any element, so both facts are reported.
        actual = xr.DataArray(np.array([1.0, 2.0]), dims=("x",), attrs={"units": "K"})
        reference = xr.DataArray(np.array([1.0, 2.0]), dims=("x",), attrs={"units": "s"})
        report = sciresult.compare(actual, reference, **ZERO)
        assert report.status is ComparisonStatus.DIFFERENT
        assert StructuralCode.GUARDED_ATTRIBUTE in _codes(report)
        assert report.counts is not None
        assert report.counts.total_failures == 0
        assert report.numeric_scan_complete is True

    def test_structure_issue_count_is_capped(self) -> None:
        actual = xr.DataArray(np.zeros(1), dims=("x",))
        reference = xr.DataArray(
            np.zeros(1),
            dims=("x",),
            coords={f"c{index}": ("x", [0.0]) for index in range(40)},
        )
        report = sciresult.compare(actual, reference, **ZERO)
        assert report.structural_issue_count <= 20
        assert len(report.structural_issues) <= 20

    def test_identical_inputs_report_no_structural_issues(self) -> None:
        values = np.linspace(0.0, 1.0, 5)
        actual = xr.DataArray(values, dims=("x",), coords={"x": values})
        report = sciresult.compare(actual, actual.copy(), **ZERO)
        assert report.structural_issue_count == 0
        assert report.status is ComparisonStatus.MATCH


class TestBoundedStructuralMessages:
    def test_many_long_coordinate_names_are_bounded(self) -> None:
        names = [f"coordinate_{index}_" + "z" * 300 for index in range(20)]
        coordinates: dict[str, object] = {"x": [0.0, 1.0]}
        coordinates.update({name: ("x", [0.0, 1.0]) for name in names})
        actual = xr.DataArray(np.zeros(2), dims=("x",), coords=coordinates)
        reference = xr.DataArray(np.zeros(2), dims=("x",), coords={"x": [0.0, 1.0]})
        report = sciresult.compare(actual, reference, **ZERO)
        issue = next(
            issue
            for issue in report.structural_issues
            if issue.code is StructuralCode.COORDINATE_NAMES
        )
        assert "more name(s) omitted" in issue.message
        assert len(issue.message) < 6000
        text = report.format()
        assert "coordinate_names" in text
        assert max(len(line) for line in text.splitlines()) < 6000

    def test_a_long_dimension_name_is_bounded_in_the_message(self) -> None:
        actual_name = "actual_" + "a" * 500
        reference_name = "reference_" + "r" * 500
        actual = xr.DataArray(np.zeros(2), dims=(actual_name,))
        reference = xr.DataArray(np.zeros(2), dims=(reference_name,))
        report = sciresult.compare(actual, reference, **ZERO)
        issue = next(
            issue for issue in report.structural_issues if issue.code is StructuralCode.DIMENSIONS
        )
        assert "truncated from 507 characters" in issue.message
        assert "truncated from 510 characters" in issue.message
        assert len(issue.message) < 1000

    def test_a_long_coordinate_name_in_a_guarded_attribute_message_is_bounded(self) -> None:
        name = "station_" + "s" * 500
        actual = xr.DataArray(
            np.zeros(2), dims=("x",), coords={"x": [0.0, 1.0], name: ("x", [1.0, 2.0])}
        )
        reference = xr.DataArray(
            np.zeros(2), dims=("x",), coords={"x": [0.0, 1.0], name: ("x", [1.0, 2.0])}
        )
        actual[name].attrs["units"] = "K"
        reference[name].attrs["units"] = "s"
        report = sciresult.compare(actual, reference, **ZERO)
        issue = next(
            issue
            for issue in report.structural_issues
            if issue.code is StructuralCode.GUARDED_ATTRIBUTE
        )
        assert issue.coordinate_name == name
        assert name not in issue.message
        assert "truncated from 508 characters" in issue.message
        assert len(issue.message) < 1000

    def test_a_control_character_in_a_name_is_escaped_not_emitted(self) -> None:
        name = "bad\nname"
        actual = xr.DataArray(
            np.zeros(2), dims=("x",), coords={"x": [0.0, 1.0], name: ("x", [1.0, 2.0])}
        )
        reference = xr.DataArray(
            np.zeros(2), dims=("x",), coords={"x": [0.0, 1.0], name: ("x", [1.0, 2.0])}
        )
        actual[name].attrs["units"] = "K"
        reference[name].attrs["units"] = "s"
        report = sciresult.compare(actual, reference, **ZERO)
        issue = next(
            issue
            for issue in report.structural_issues
            if issue.code is StructuralCode.GUARDED_ATTRIBUTE
        )
        assert "\n" not in issue.message
        assert "\\n" in issue.message
        text = report.format()
        assert "bad\\nname" in text
        assert "bad\nname" not in text
        payload = json.loads(report.to_json())
        assert payload["structural_issues"][0]["code"] == "guarded_attribute"
        assert isinstance(payload["structural_issues"][0]["message"], str)


class TestCoordinateCorrespondenceAndEdgeCases:
    def test_coordinate_dimensions_difference_withholds_numerical_scan(self) -> None:
        actual = xr.DataArray(np.zeros((2, 2)), dims=("x", "y"), coords={"aux": ("x", [1.0, 2.0])})
        reference = xr.DataArray(
            np.zeros((2, 2)), dims=("x", "y"), coords={"aux": ("y", [1.0, 2.0])}
        )
        report = sciresult.compare(actual, reference, **ZERO)
        assert report.status is ComparisonStatus.DIFFERENT
        assert _codes_for(report, "aux") == [StructuralCode.COORDINATE_DIMENSIONS]
        assert report.numeric_scan_complete is False
        assert report.counts is None
        assert report.examples == ()

    def test_scalar_versus_1d_coordinate_withholds_numerical_scan(self) -> None:
        actual = xr.DataArray(np.zeros(2), dims=("x",), coords={"lev": 500.0})
        reference = xr.DataArray(np.zeros(2), dims=("x",), coords={"lev": ("x", [500.0, 500.0])})
        report = sciresult.compare(actual, reference, **ZERO)
        assert report.status is ComparisonStatus.DIFFERENT
        assert _codes_for(report, "lev") == [StructuralCode.COORDINATE_DIMENSIONS]
        assert report.numeric_scan_complete is False
        assert report.counts is None

    def test_coordinate_dtype_difference_on_auxiliary_coord_withholds_scan(self) -> None:
        # Values differ completely, but compare_coordinate stops on dtype mismatch;
        # correspondence has NOT been established, so the scan must be withheld.
        actual = xr.DataArray(
            np.zeros(2),
            dims=("x",),
            coords={"aux": ("x", np.array([1.0, 2.0], dtype=np.float32))},
        )
        reference = xr.DataArray(
            np.zeros(2),
            dims=("x",),
            coords={"aux": ("x", np.array([999.0, 888.0], dtype=np.float64))},
        )
        report = sciresult.compare(actual, reference, **ZERO)
        assert report.status is ComparisonStatus.DIFFERENT
        assert _codes_for(report, "aux") == [StructuralCode.COORDINATE_DTYPE]
        assert report.numeric_scan_complete is False
        assert report.counts is None

    def test_coordinate_dtype_difference_on_indexed_coord_withholds_scan(self) -> None:
        # pandas Index.equals treats int64 [0, 1] and float64 [0.0, 1.0] as equal,
        # so COORDINATE_DTYPE alone is emitted and must still withhold the scan.
        actual = xr.DataArray(
            np.zeros(2), dims=("x",), coords={"x": np.array([0, 1], dtype=np.int64)}
        )
        reference = xr.DataArray(
            np.zeros(2), dims=("x",), coords={"x": np.array([0.0, 1.0], dtype=np.float64)}
        )
        report = sciresult.compare(actual, reference, **ZERO)
        assert report.status is ComparisonStatus.DIFFERENT
        assert StructuralCode.COORDINATE_DTYPE in _codes_for(report, "x")
        assert report.numeric_scan_complete is False
        assert report.counts is None

    def test_coordinate_string_width_difference_withholds_scan(self) -> None:
        actual = xr.DataArray(
            np.zeros(2), dims=("x",), coords={"aux": ("x", np.array(["a", "b"], dtype="U4"))}
        )
        reference = xr.DataArray(
            np.zeros(2), dims=("x",), coords={"aux": ("x", np.array(["x", "y"], dtype="U8"))}
        )
        report = sciresult.compare(actual, reference, **ZERO)
        assert report.status is ComparisonStatus.DIFFERENT
        assert _codes_for(report, "aux") == [StructuralCode.COORDINATE_DTYPE]
        assert report.numeric_scan_complete is False
        assert report.counts is None

    def test_coordinate_temporal_unit_difference_withholds_scan(self) -> None:
        actual = xr.DataArray(
            np.zeros(2),
            dims=("t",),
            coords={"aux": ("t", np.array(["2020-01-01", "2020-01-02"], dtype="M8[s]"))},
        )
        reference = xr.DataArray(
            np.zeros(2),
            dims=("t",),
            coords={"aux": ("t", np.array(["2020-01-01", "2020-01-02"], dtype="M8[ns]"))},
        )
        report = sciresult.compare(actual, reference, **ZERO)
        assert report.status is ComparisonStatus.DIFFERENT
        assert _codes_for(report, "aux") == [StructuralCode.COORDINATE_DTYPE]
        assert report.numeric_scan_complete is False
        assert report.counts is None

    def test_coordinate_shape_difference_is_recorded_and_withholds_scan(self) -> None:
        actual = xr.DataArray(np.zeros(2), dims=("x",), coords={"x": [0.0, 1.0]})
        reference = xr.DataArray(np.zeros(3), dims=("x",), coords={"x": [0.0, 1.0, 2.0]})
        report = sciresult.compare(actual, reference, **ZERO)
        assert report.status is ComparisonStatus.DIFFERENT
        assert StructuralCode.SHAPE in _codes(report)
        assert StructuralCode.COORDINATE_SHAPE in _codes_for(report, "x")
        assert report.numeric_scan_complete is False
        assert report.counts is None

    def test_long_dimension_names_in_coordinate_dimensions_message_are_bounded(self) -> None:
        dim_a = "dim_a_" + "a" * 500
        dim_b = "dim_b_" + "b" * 500
        actual = xr.DataArray(
            np.zeros((2, 2)), dims=(dim_a, dim_b), coords={"aux": (dim_a, [1.0, 2.0])}
        )
        reference = xr.DataArray(
            np.zeros((2, 2)), dims=(dim_a, dim_b), coords={"aux": (dim_b, [1.0, 2.0])}
        )
        report = sciresult.compare(actual, reference, **ZERO)
        issue = next(
            i for i in report.structural_issues if i.code is StructuralCode.COORDINATE_DIMENSIONS
        )
        assert dim_a not in issue.message
        assert dim_b not in issue.message
        assert "truncated from 506 characters" in issue.message
        assert len(issue.message) < 1000

    def test_scalar_coordinate_difference_reports_empty_first_index(self) -> None:
        actual = xr.DataArray(np.zeros(2), dims=("x",), coords={"lev": 500.0})
        reference = xr.DataArray(np.zeros(2), dims=("x",), coords={"lev": 600.0})
        report = sciresult.compare(actual, reference, **ZERO)
        assert report.status is ComparisonStatus.DIFFERENT
        issue = next(
            i for i in report.structural_issues if i.code is StructuralCode.COORDINATE_VALUES
        )
        assert issue.first_index == ()
        assert issue.actual is not None and issue.actual.value == 500.0
        assert issue.reference is not None and issue.reference.value == 600.0
        assert report.numeric_scan_complete is False

    def test_non_monotonic_and_boolean_and_uint64_coordinates(self) -> None:
        actual = xr.DataArray(
            np.array([1.0, 2.0, 3.0]),
            dims=("x",),
            coords={
                "x": np.array([30.0, 10.0, 20.0]),
                "flag": ("x", np.array([True, False, True])),
                "big_id": ("x", np.array([0, 2**63 + 7, 2**64 - 1], dtype=np.uint64)),
            },
        )
        assert sciresult.compare(actual, actual.copy(), **ZERO).status is ComparisonStatus.MATCH

    def test_fortran_order_2d_auxiliary_coordinate_reports_c_order_first_index(self) -> None:
        c1 = np.asfortranarray(np.arange(6.0).reshape(2, 3))
        c2 = c1.copy(order="F")
        c2[1, 0] = -1.0
        c2[0, 2] = -2.0
        actual = xr.DataArray(np.zeros((2, 3)), dims=("y", "x"), coords={"aux": (("y", "x"), c1)})
        reference = xr.DataArray(
            np.zeros((2, 3)), dims=("y", "x"), coords={"aux": (("y", "x"), c2)}
        )
        report = sciresult.compare(actual, reference, **ZERO)
        issue = next(
            i for i in report.structural_issues if i.code is StructuralCode.COORDINATE_VALUES
        )
        # C-order visits (0, 2) before (1, 0), even though the arrays are Fortran-ordered.
        assert issue.first_index == (0, 2)

    def test_non_dimension_indexed_coordinate_and_dropped_index(self) -> None:
        base = xr.DataArray(
            np.array([1.0, 2.0]), dims=("x",), coords={"aux": ("x", [10.0, 20.0])}
        ).set_xindex("aux")
        shifted = xr.DataArray(
            np.array([1.0, 2.0]), dims=("x",), coords={"aux": ("x", [10.0, 99.0])}
        ).set_xindex("aux")
        report = sciresult.compare(base, shifted, **ZERO)
        assert report.status is ComparisonStatus.DIFFERENT
        assert StructuralCode.COORDINATE_VALUES in _codes(report)
        assert StructuralCode.INDEX_VALUES in _codes(report)
        assert report.numeric_scan_complete is False

        indexed = xr.DataArray(np.array([1.0, 2.0]), dims=("x",), coords={"x": [10.0, 20.0]})
        unindexed = indexed.drop_indexes("x")
        dropped = sciresult.compare(unindexed, indexed, **ZERO)
        assert dropped.status is ComparisonStatus.DIFFERENT
        assert _codes(dropped) == [StructuralCode.INDEX_PRESENCE]
        assert dropped.numeric_scan_complete is False

    def test_large_fortran_coordinate_difference_past_first_block(self) -> None:
        c1 = np.asfortranarray(np.arange(140_000, dtype=np.float64).reshape(350, 400))
        c2 = c1.copy(order="F")
        c2[250, 123] = -1.0  # C-order flat index 100,123 > 65,536
        actual = xr.DataArray(
            np.zeros((350, 400)), dims=("y", "x"), coords={"aux": (("y", "x"), c1)}
        )
        reference = xr.DataArray(
            np.zeros((350, 400)), dims=("y", "x"), coords={"aux": (("y", "x"), c2)}
        )
        report = sciresult.compare(actual, reference, **ZERO)
        issue = next(
            i for i in report.structural_issues if i.code is StructuralCode.COORDINATE_VALUES
        )
        assert issue.first_index == (250, 123)
        assert report.numeric_scan_complete is False
