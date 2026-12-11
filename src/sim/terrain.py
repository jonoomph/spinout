# terrain.py
import numpy as np

def build_terrain_vertices(terrain):
    res_x = terrain.res_x
    res_z = terrain.res_z
    csx = terrain.cell_size_x
    csz = terrain.cell_size_z
    color = np.asarray(terrain.color, dtype='f4')
    num_cells = (res_x - 1) * (res_z - 1)

    # Generate all cell indices
    I, J = np.meshgrid(np.arange(res_x - 1), np.arange(res_z - 1), indexing='ij')
    I = I.ravel()
    J = J.ravel()

    # Get all quad corners
    x1 = I * csx
    z1 = J * csz
    x2 = (I + 1) * csx
    z2 = (J + 1) * csz
    h11 = terrain.heights[I, J]
    h21 = terrain.heights[I + 1, J]
    h22 = terrain.heights[I + 1, J + 1]
    h12 = terrain.heights[I, J + 1]

    # Vertices for each quad (p1, p2, p3, p4)
    p1 = np.stack([x1, h11, z1], axis=-1)
    p2 = np.stack([x2, h21, z1], axis=-1)
    p3 = np.stack([x2, h22, z2], axis=-1)
    p4 = np.stack([x1, h12, z2], axis=-1)

    # For each quad, generate four triangle strips:
    # (p1->p2), (p2->p3), (p3->p4), (p4->p1)
    verts = np.concatenate([
        np.concatenate([p1, p2], axis=-1),
        np.concatenate([p2, p3], axis=-1),
        np.concatenate([p3, p4], axis=-1),
        np.concatenate([p4, p1], axis=-1)
    ], axis=0)
    # verts shape: (4 * num_cells, 6) -- (p, p)

    # Interleave color for each vertex (one color per vertex triplet)
    # Each "edge" above produces two vertices, so duplicate color for both
    colors = np.tile(color, (verts.shape[0], 1))
    # Flatten into (N, xyzrgb)
    vertices = np.concatenate([verts[:, :3], colors, verts[:, 3:], colors], axis=1)
    # Now, split into triangles (as in your original function)
    # Each quad produces four lines (eight vertices, to be interpreted as lines, not triangles)
    # If you want triangles (not lines), switch to below approach!

    # Generate triangles from quad (2 triangles per quad)
    tri_verts = np.concatenate([
        # First triangle: p1, p2, p3
        np.concatenate([p1, p2, p3], axis=0),
        # Second triangle: p1, p3, p4
        np.concatenate([p1, p3, p4], axis=0)
    ], axis=0)
    tri_colors = np.tile(color, (tri_verts.shape[0], 1))
    vertices = np.concatenate([tri_verts, tri_colors], axis=1)

    return vertices.astype('f4')


def _ground_shade(x, z):
    """Brightness factor for ground at ``x, z``: smooth patches plus a fine grain.

    A fixed function of position, so the same world always looks the same.
    """
    def lattice(ix, iz):
        v = np.sin(ix * 127.1 + iz * 311.7) * 43758.5453
        return v - np.floor(v)

    def smooth(scale):
        u, v = x / scale, z / scale
        iu, iv = np.floor(u), np.floor(v)
        fu, fv = u - iu, v - iv
        fu, fv = fu * fu * (3 - 2 * fu), fv * fv * (3 - 2 * fv)
        a, b = lattice(iu, iv), lattice(iu + 1, iv)
        c, d = lattice(iu, iv + 1), lattice(iu + 1, iv + 1)
        return (a * (1 - fu) + b * fu) * (1 - fv) + (c * (1 - fu) + d * fu) * fv

    grain = lattice(np.floor(x * 3.1), np.floor(z * 3.1) + 57.0)
    return 0.86 + 0.16 * smooth(55.0) + 0.10 * smooth(13.0) + 0.05 * grain


def build_terrain_triangles(terrain):
    """Vectorized and efficient mesh builder, matching original output shapes."""
    res_x = terrain.res_x
    res_z = terrain.res_z
    csx = terrain.cell_size_x
    csz = terrain.cell_size_z
    color = np.asarray(terrain.color, dtype='f4')
    num_cells = (res_x - 1) * (res_z - 1)

    # Grid indices for each cell
    I, J = np.meshgrid(np.arange(res_x - 1), np.arange(res_z - 1), indexing='ij')
    I = I.ravel()
    J = J.ravel()
    # Cells left out of the mesh (a tunnel mouth).
    holes = getattr(terrain, "hole_mask", None)
    if holes is not None:
        keep = ~np.asarray(holes, dtype=bool)[I, J]
        I, J = I[keep], J[keep]

    # Get all quad corners
    x1 = I * csx
    z1 = J * csz
    x2 = (I + 1) * csx
    z2 = (J + 1) * csz
    h11 = terrain.heights[I, J]
    h21 = terrain.heights[I + 1, J]
    h22 = terrain.heights[I + 1, J + 1]
    h12 = terrain.heights[I, J + 1]

    # Vertices for each quad
    p1 = np.stack([x1, h11, z1], axis=-1)
    p2 = np.stack([x2, h21, z1], axis=-1)
    p3 = np.stack([x2, h22, z2], axis=-1)
    p4 = np.stack([x1, h12, z2], axis=-1)

    # Two triangles per quad: [p1, p2, p3], [p1, p3, p4]
    tri1 = np.stack([p1, p2, p3], axis=1)  # shape: (num_cells, 3, 3)
    tri2 = np.stack([p1, p3, p4], axis=1)
    all_tris = np.concatenate([tri1, tri2], axis=0).reshape(-1, 3)

    # Ground is never one flat colour: broad patches a little lighter or
    # darker, and a slight difference from one triangle to the next.
    colors = np.tile(color, (all_tris.shape[0], 1)).astype('f4')
    centre = all_tris.reshape(-1, 3, 3).mean(axis=1)
    shade = _ground_shade(centre[:, 0], centre[:, 2])
    colors[:, :3] = np.clip(colors[:, :3] * np.repeat(shade, 3)[:, None], 0.0, 1.0)

    # Unlit (basic) mesh: position + color
    basic = np.concatenate([all_tris, colors], axis=1).astype('f4')

    # Compute flat normals for each triangle (one normal per triangle, shared by its 3 vertices)
    v0 = all_tris[0::3]
    v1 = all_tris[1::3]
    v2 = all_tris[2::3]
    normals = np.cross(v2 - v0, v1 - v0)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / (norms + 1e-8)

    # Each triangle: 3 vertices, so repeat each normal 3x
    normals_repeated = np.repeat(normals, 3, axis=0)

    # Lit mesh: position + normal + color
    lit = np.concatenate([
        all_tris,
        normals_repeated,
        colors
    ], axis=1).astype('f4')

    return basic, lit
