"""Vehicles and people for traffic: random specifications, meshes, poses and traits.

    from src.sim.actors import random_vehicle_spec, build_vehicle, random_driver

    spec = random_vehicle_spec(seed)          # what it is: kind, size, colour, extras
    model = build_vehicle(spec)               # its mesh, with parts and bones
    driver = random_driver(seed, spec.kind)   # how it is driven

See ``vehicles``, ``people`` and ``traits`` for each side of it, and
``tools/actor_review.py`` for a page of pictures.
"""

from .mesh import ActorModel, Lamp, Part, Wheel, placed, wheel_pose
from .people import (
    PersonSpec, build_person, build_rider, cycle_rate, gait_for, pose_person, pose_rider, random_cyclist,
    random_group, random_motorcyclist, random_person_spec, stride_length,
)
from .traits import (
    CyclistTraits, DriverTraits, WalkerTraits, random_cyclist_traits, random_driver, random_walker,
)
from .vehicles import (
    CAR_KINDS, TRUCK_KINDS, VEHICLE_KINDS, VEHICLE_MIX, VehicleSpec, assembled, build_vehicle, pedal_pose,
    random_vehicle_spec, trailer_offset,
)

__all__ = [
    "ActorModel", "CAR_KINDS", "CyclistTraits", "DriverTraits", "Lamp", "Part", "PersonSpec", "TRUCK_KINDS",
    "VEHICLE_KINDS", "VEHICLE_MIX", "VehicleSpec", "WalkerTraits", "Wheel", "assembled", "build_person",
    "build_rider", "build_vehicle", "cycle_rate", "gait_for", "pedal_pose", "placed", "pose_person", "pose_rider",
    "random_cyclist", "random_cyclist_traits", "random_driver", "random_group", "random_motorcyclist",
    "random_person_spec", "random_vehicle_spec", "random_walker", "stride_length", "trailer_offset", "wheel_pose",
]
