# (C) Copyright 2024 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import numpy as np
import earthkit.data as ekd

from anemoi.transform.filter import SingleFieldFilter
from anemoi.transform.filters.fields import filter_registry

class FlipLatLon(SingleFieldFilter):
    """A filter to flip field data along the latitude (north-south) or longitude (west-east) axis.

    Applies np.flipud to the 2D field array, reversing the order of latitude rows.
    The transformation is its own inverse (flip twice = identity).

    Notes
    -----
    Only valid for regular lat/lon grids where to_numpy() returns a 2D array.
    """

    optional_inputs = {"axis": "lat"}
    required_inputs = ["field_shape"]
    _flip_axis: int | None = None

    def prepare_filter(self):
        if self.axis not in ("lat", "lon"):
            raise ValueError(f"axis must be 'lat' or 'lon', got {self.axis!r}")

        self._flip_axis = {"lat": 0, "lon": 1}.get(self.axis)

    def forward_transform(self, field: ekd.Field) -> ekd.Field:
        data = np.flip(field.to_numpy().reshape(self.field_shape), axis=self._flip_axis).ravel()
        return self.new_field_from_numpy(data, template=field)

    def backward_transform(self, field: ekd.Field) -> ekd.Field:
        """Flip data along the latitude axis (self-inverse)."""
        return self.forward_transform(field)

filter_registry.register("flip", FlipLatLon)
