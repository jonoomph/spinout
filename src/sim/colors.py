"""Centralised color palette for Spinout simulation."""

# Wireframe and generic edge color
WIRE_COLOR = (1.0, 1.0, 1.0, 1.0)

# Car and wheel colors
CAR_BODY_COLOR = (252/255, 255/255, 255/255, 1.0)
WHEEL_DEFAULT_COLOR = (0.2, 0.2, 0.2, 1.0)
WIND_COLOR = (200/255, 200/255, 255/255, 1.0)
# Light blue accent for ambient wind indicators rendered on the car corners.
AMBIENT_WIND_COLOR = (170/255, 210/255, 1.0, 1.0)

# Terrain base colors
TERRAIN_DEFAULT_COLOR = (34/255, 139/255, 34/255, 1.0)
TERRAIN_GRASS_COLOR = (90/255, 120/255, 60/255, 1.0)
TERRAIN_DIRT_COLOR = (0.45, 0.36, 0.27, 1.0)
TERRAIN_SAND_COLOR = (0.76, 0.70, 0.50, 1.0)
TERRAIN_SNOW_COLOR = (1.0, 1.0, 1.0, 1.0)

# Road surface colors
ROAD_ASPHALT_COLOR = (0.34, 0.34, 0.34, 1.0)
ROAD_CONCRETE_COLOR = (0.5, 0.5, 0.5, 1.0)
ROAD_GRAVEL_COLOR = (0.5, 0.5, 0.5, 1.0)
# A trail's wheel tracks (the ground between them is the ground's own colour; see roads/trails.py).
ROAD_DIRT_TRAIL_COLOR = (0.46, 0.38, 0.29, 1.0)
ROAD_GRAVEL_TRAIL_COLOR = (0.60, 0.57, 0.52, 1.0)

# Fog colors
FOG_DEFAULT_COLOR = (0.8, 0.8, 0.8)
FOG_DUST_COLOR = (0.8, 0.7, 0.5)

# Sky box gradient colors
SKY_BOTTOM_COLOR = (0.8, 0.8, 0.8, 1.0)
SKY_HORIZON_COLOR = (1.0, 1.0, 1.0, 1.0)
SKY_TOP_COLOR = (135/255, 206/255, 235/255, 1.0)

# Sun light color
SUN_LIGHT_COLOR = (1.0, 1.0, 1.0)
