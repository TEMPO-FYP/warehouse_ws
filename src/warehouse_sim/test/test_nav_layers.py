# Copyright 2026 TEMPO Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for the drivable-surface model."""

import math
import os

import numpy as np
import pytest
from warehouse_sim.nav_layers import NavLayers

LAYERS = os.path.join(os.path.dirname(__file__), '..', 'maps', 'warehouse_map_layers.yaml')
MEZZ_Z = 5.0762
TAN12 = math.tan(math.radians(12.0))


@pytest.fixture(scope='module')
def layers() -> NavLayers:
    return NavLayers.from_file(LAYERS)


def test_surface_heights(layers) -> None:
    ramp = layers.ramps[0]
    assert layers.surface_z(0.0, 0.0) == pytest.approx(0.0)
    assert layers.surface_z(-24.0, 20.0) == pytest.approx(MEZZ_Z)
    assert layers.surface_z(-14.2, 14.0) == pytest.approx((14.0 - ramp.y_foot) * TAN12)
    assert layers.surface_z(-14.2, 27.7) == pytest.approx(MEZZ_Z)        # landing
    assert layers.surface_z(-14.2, ramp.y_foot - 0.5) == pytest.approx(0.0)
    z = layers.surface_z(np.array([0.0, -24.0]), np.array([0.0, 20.0]))
    assert z == pytest.approx([0.0, MEZZ_Z])


def test_level_at(layers) -> None:
    assert layers.level_at(0.0, 0.0) == 'ground'
    assert layers.level_at(-24.0, 20.0) == 'mezzanine'
    assert layers.level_at(-14.2, 14.0) == 'mezzanine_ramp'
    assert layers.level_at(-14.2, 27.7) == 'mezzanine'


def test_floor_z_for_fixtures(layers) -> None:
    assert layers.floor_z_for_point(-16.5, 16.0, 5.43) == pytest.approx(MEZZ_Z)  # pedestal 9
    assert layers.floor_z_for_point(-24.0, 20.0, 5.43) == pytest.approx(MEZZ_Z)  # pedestal 10
    assert layers.floor_z_for_point(-15.3, 0.87, 0.35) == pytest.approx(0.0)     # pedestal 1
    # Something on the ground under the mezzanine footprint stays on the ground floor.
    assert layers.floor_z_for_point(-24.0, 20.0, 0.35) == pytest.approx(0.0)


def test_travel_distance_goes_via_the_ramp(layers) -> None:
    ramp = layers.ramps[0]
    spawn, pedestal = (0.0, -3.0), (-24.0, 20.0)
    assert layers.level_for_point(*pedestal, 5.43) == 'mezzanine'
    assert layers.level_for_point(*spawn, 0.13) == 'ground'
    up = layers.travel_distance(spawn, 'ground', pedestal, 'mezzanine')
    expected = (math.dist(spawn, ramp.foot_point) + ramp.length_m
                + math.dist(ramp.top_point, pedestal))
    assert up == pytest.approx(expected)
    assert up > math.dist(spawn, pedestal) + 10.0
    assert layers.travel_distance(pedestal, 'mezzanine', spawn, 'ground') == pytest.approx(up)
    assert layers.travel_distance(spawn, 'ground', (3.0, 1.0), 'ground') == pytest.approx(5.0)
    assert layers.travel_distance(spawn, 'ground', pedestal, 'attic') == \
        pytest.approx(math.dist(spawn, pedestal))
