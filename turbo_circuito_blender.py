"""Turbo Circuito para Blender 5.x (pensado y probado con 5.3).
Uso: pestaña Scripting > Abrir este archivo > Ejecutar (Alt+P).
Luego, en la vista 3D: tecla N > pestaña "Turbo" > Conducir.
W/S o flechas: acelerar/frenar · A/D: girar · Espacio: turbo · R: reiniciar · Esc: salir
"""
import math
import random
import time

import bpy
import numpy as np
from mathutils import Vector, noise

HW, WALL, N, S, LAPS = 11.0, 17.0, 800, 1.8, 3
POINTS = [(0, 0), (0, 120), (30, 180), (100, 190), (160, 150), (150, 90), (100, 60),
          (110, 0), (180, -30), (190, -110), (130, -160), (40, -150), (0, -90)]


# ---------------------------------------------------------------- circuito
def track_points():
    """Catmull-Rom cerrada, remuestreada en N puntos equidistantes."""
    pts = [Vector((x * S, y * S, 0)) for x, y in POINTS]
    dense = []
    for i in range(len(pts)):
        p0, p1, p2, p3 = (pts[(i + k - 1) % len(pts)] for k in range(4))
        for j in range(60):
            t = j / 60
            dense.append(0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                                + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3))
    dense.append(dense[0])
    dist = [0.0]
    for a, b in zip(dense, dense[1:]):
        dist.append(dist[-1] + (b - a).length)
    out, k = [], 0
    for i in range(N):
        d = dist[-1] * i / N
        while dist[k + 1] < d:
            k += 1
        out.append(dense[k].lerp(dense[k + 1], (d - dist[k]) / max(dist[k + 1] - dist[k], 1e-6)))
    return out


P = track_points()
T = [(P[(i + 1) % N] - P[i - 1]).normalized() for i in range(N)]
LEFT = [Vector((-t.y, t.x, 0)) for t in T]
STEP = sum((P[(i + 1) % N] - P[i]).length for i in range(N)) / N


# ---------------------------------------------------------------- texturas PBR
def image(name, rgb, data=False):
    h, w = rgb.shape[:2]
    img = bpy.data.images.new(name, w, h, alpha=True)
    if data:
        img.colorspace_settings.name = "Non-Color"
    rgba = np.ones((h, w, 4), np.float32)
    rgba[..., :3] = rgb
    img.pixels.foreach_set(rgba.ravel())
    img.pack()
    return img


def height_field(size, seed):
    rng = np.random.default_rng(seed)
    h = np.zeros((size, size), np.float32)
    for cells, amp in ((16, 0.35), (64, 0.35), (256, 0.30)):
        grid = rng.random((cells, cells)).astype(np.float32)
        x = np.arange(size) * cells / size
        i = x.astype(int)
        f = (x - i).astype(np.float32)
        j = (i + 1) % cells
        rows = grid[i] * (1 - f[:, None]) + grid[j] * f[:, None]
        h += amp * (rows[:, i] * (1 - f) + rows[:, j] * f)
    return h


def normal_from_height(h, strength):
    dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * strength
    dy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * strength
    n = np.dstack((-dx, -dy, np.ones_like(h)))
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return n * 0.5 + 0.5


def material(name, color, rough=0.5, metal=0.0, coat=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    b.inputs["Coat Weight"].default_value = coat
    m.diffuse_color = (*color, 1)
    return m


def textured_material(name, c1, c2, rough, bump, seed):
    """PBR completo: mapa de color, de rugosidad y NORMAL MAP."""
    h = height_field(512, seed)
    t = np.clip((h - 0.3) * 2.2, 0, 1)[..., None]
    color = np.array(c1, np.float32) * (1 - t) + np.array(c2, np.float32) * t
    r = np.clip(rough + (h - 0.5) * 0.35, 0, 1)
    m = material(name, c1, rough)
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]

    def tex(img):
        node = nt.nodes.new("ShaderNodeTexImage")
        node.image = img
        return node

    nt.links.new(tex(image(name + "_color", color)).outputs["Color"], b.inputs["Base Color"])
    nt.links.new(tex(image(name + "_rugosidad", np.dstack((r, r, r)), True)).outputs["Color"],
                 b.inputs["Roughness"])
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nt.links.new(tex(image(name + "_normal", normal_from_height(h, bump), True)).outputs["Color"],
                 nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], b.inputs["Normal"])
    return m


def cloud_material():
    m = bpy.data.materials.new("Nube")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    L = nt.links.new

    def node(kind, **props):
        n = nt.nodes.new(kind)
        for k, v in props.items():
            setattr(n, k, v)
        return n

    def math_node(op, a, b):
        n = node("ShaderNodeMath", operation=op)
        for sock, val in zip(n.inputs, (a, b)):
            if isinstance(val, (int, float)):
                sock.default_value = val
            else:
                L(val, sock)
        return n.outputs[0]

    coord = node("ShaderNodeTexCoord")
    info = node("ShaderNodeObjectInfo")
    offset = node("ShaderNodeVectorMath", operation="ADD")
    L(coord.outputs["Object"], offset.inputs[0])
    L(info.outputs["Location"], offset.inputs[1])  # cada instancia sale distinta
    nz = node("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 2.2
    nz.inputs["Detail"].default_value = 5
    L(offset.outputs[0], nz.inputs["Vector"])
    length = node("ShaderNodeVectorMath", operation="LENGTH")
    L(coord.outputs["Object"], length.inputs[0])
    falloff = math_node("SUBTRACT", 1.0, length.outputs["Value"])
    d = math_node("ADD", falloff, math_node("MULTIPLY", math_node("SUBTRACT", nz.outputs["Fac"], 0.55), 3.0))
    d = math_node("MULTIPLY", math_node("MINIMUM", math_node("MAXIMUM", d, 0.0), 1.0), 0.16)
    vol = node("ShaderNodeVolumePrincipled")
    vol.inputs["Color"].default_value = (0.95, 0.96, 1.0, 1)
    vol.inputs["Anisotropy"].default_value = 0.35
    L(d, vol.inputs["Density"])
    L(vol.outputs[0], node("ShaderNodeOutputMaterial").inputs["Volume"])
    return m


# ---------------------------------------------------------------- geometría
def mesh_object(name, verts, faces, mats, coll, uvs=None, face_mats=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    for m in mats:
        me.materials.append(m)
    if uvs:
        layer = me.uv_layers.new()
        for loop, uv in zip(layer.data, uvs):
            loop.uv = uv
    if face_mats:
        for poly, i in zip(me.polygons, face_mats):
            poly.material_index = i
    me.update()
    ob = bpy.data.objects.new(name, me)
    coll.objects.link(ob)
    return ob


def ribbon(name, a, b, za, zb, mats, coll, stripe=0):
    verts, faces, uvs, fm = [], [], [], []
    for i in range(N + 1):
        k = i % N
        for off, z in ((a, za), (b, zb)):
            verts.append(P[k] + LEFT[k] * off + Vector((0, 0, z)))
    width = math.hypot(b - a, zb - za)
    for i in range(N):
        v = i * 2
        faces.append((v, v + 2, v + 3, v + 1))
        u0, u1 = i * STEP / 8, (i + 1) * STEP / 8
        uvs += [(0, u0), (0, u1), (width / 8, u1), (width / 8, u0)]
        fm.append((i // stripe) % len(mats) if stripe else 0)
    return mesh_object(name, verts, faces, mats, coll, uvs, fm)


def box_mesh(name, sx, sy, sz, mat, bevel=0.12):
    import bmesh
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1)
    bmesh.ops.scale(bm, vec=(sx, sy, sz), verts=bm.verts)
    if bevel:
        bmesh.ops.bevel(bm, geom=bm.edges[:], offset=bevel, segments=3, affect="EDGES")
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mat)
    return me


def cone_mesh(name, r1, r2, depth, mat, segments=12):
    import bmesh
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=segments, radius1=r1, radius2=r2, depth=depth)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mat)
    return me


def put(coll, mesh, loc=(0, 0, 0), rot=(0, 0, 0), parent=None, name=None):
    ob = bpy.data.objects.new(name or mesh.name, mesh)  # comparte la malla = instancia
    ob.location, ob.rotation_euler, ob.parent = loc, rot, parent
    coll.objects.link(ob)
    return ob


def new_collection(name, parent=None):
    c = bpy.data.collections.new(name)
    if parent:
        parent.children.link(c)
    return c


# ---------------------------------------------------------------- escena
CARS = []


def build():
    CARS.clear()
    for store in (bpy.data.objects, bpy.data.meshes, bpy.data.materials, bpy.data.images,
                  bpy.data.collections, bpy.data.lights, bpy.data.cameras, bpy.data.worlds):
        for item in list(store):
            store.remove(item)
    scene = bpy.context.scene
    root = scene.collection
    random.seed(7)

    asphalt = textured_material("Asfalto", (0.07, 0.074, 0.082), (0.19, 0.19, 0.2), 0.75, 5.0, 1)
    grass = textured_material("Cesped", (0.08, 0.27, 0.035), (0.22, 0.48, 0.09), 0.9, 3.0, 2)
    red = material("Rojo", (0.6, 0.02, 0.015), 0.45)
    white = material("Blanco", (0.8, 0.8, 0.8), 0.45)
    blue = material("Azul", (0.02, 0.1, 0.55), 0.4)
    rubber = material("Goma", (0.008, 0.008, 0.008), 0.85)
    chrome = material("Metal", (0.75, 0.76, 0.8), 0.18, 1.0)
    glass = material("Cristal", (0.02, 0.04, 0.07), 0.04, 0.6)
    bark = material("Tronco", (0.12, 0.055, 0.02), 0.95)
    leaf = material("Hojas", (0.015, 0.11, 0.03), 0.8)

    ground = mesh_object("Suelo", [(-700, -900, -0.1), (1000, -900, -0.1), (1000, 900, -0.1), (-700, 900, -0.1)],
                         [(0, 1, 2, 3)], [grass], root, [(0, 0), (140, 0), (140, 150), (0, 150)])
    ground.hide_select = True
    ribbon("Pista", -HW, HW, 0.02, 0.02, [asphalt], root)
    for s in (-1, 1):
        ribbon("Piano", s * HW, s * (HW + 1.6), 0.08, 0.08, [red, white], root, 4)
        ribbon("Barrera", s * (WALL + 1.6), s * (WALL + 1.6), 0.0, 1.8, [blue, white], root, 8)

    # línea de meta y arco
    angle = math.atan2(-T[0].x, T[0].y)
    gate = bpy.data.objects.new("Meta", None)
    gate.location, gate.rotation_euler.z = P[0], angle
    root.objects.link(gate)
    tiles = [box_mesh("Casilla" + m.name, 2, 2, 0.05, m, 0) for m in (white, rubber)]
    for x in range(11):
        for y in range(2):
            put(root, tiles[(x + y) % 2], (-10 + x * 2, y * 2 - 1, 0.07), parent=gate)
    post = box_mesh("Poste", 1, 1, 11, chrome)
    for s in (-1, 1):
        put(root, post, (s * (HW + 2.5), 0, 5.5), parent=gate)
    put(root, box_mesh("Cartel", 2 * HW + 6, 1, 2.4, red), (0, 0, 11), parent=gate)

    # INSTANCING: un solo árbol, repetido cientos de veces
    tree = new_collection("Arbol_original")
    put(tree, cone_mesh("Tronco", 0.8, 0.6, 4, bark), (0, 0, 2))
    for z, r in ((6, 4.2), (9, 3.3), (11.8, 2.3)):
        put(tree, cone_mesh("Copa", r, 0, 5, leaf), (0, 0, z))
    forest = new_collection("Bosque_instancias", root)
    count = 0
    while count < 420:
        x, y = random.uniform(-170, 520), random.uniform(-460, 500)
        if any((P[i].x - x) ** 2 + (P[i].y - y) ** 2 < (WALL + 9) ** 2 for i in range(0, N, 4)):
            continue
        e = bpy.data.objects.new("Arbol", None)
        e.instance_type, e.instance_collection = "COLLECTION", tree
        s = random.uniform(0.7, 1.5)
        e.location, e.scale, e.rotation_euler.z = (x, y, 0), (s, s, s), random.uniform(0, 6.28)
        forest.objects.link(e)
        count += 1

    # montañas
    rock = material("Roca", (0.13, 0.18, 0.28), 0.95)
    hill = cone_mesh("Montana", 1, 0, 1, rock, 7)
    for i in range(18):
        a, h = i / 18 * math.tau, random.uniform(60, 140)
        o = put(root, hill, (170 + math.cos(a) * 640, 20 + math.sin(a) * 640, h / 2 - 2))
        o.scale = (random.uniform(100, 150),) * 2 + (h,)

    # NUBES VOLUMÉTRICAS
    clouds = new_collection("Nubes", root)
    puff = box_mesh("Nube", 2, 2, 2, cloud_material(), 0)
    for i in range(22):
        o = put(clouds, puff, (random.uniform(-350, 650), random.uniform(-500, 600), random.uniform(90, 140)))
        o.scale = (random.uniform(35, 70), random.uniform(28, 55), random.uniform(12, 22))

    build_cars(root, [chrome, glass, rubber, white, red])

    # sol con SHADOW MAP
    sun_data = bpy.data.lights.new("Sol", "SUN")
    sun_data.energy, sun_data.color, sun_data.angle = 6.0, (1.0, 0.93, 0.8), math.radians(0.6)
    sun_data.use_shadow = True
    sun = bpy.data.objects.new("Sol", sun_data)
    sun.rotation_euler = (math.radians(48), math.radians(12), math.radians(35))
    root.objects.link(sun)
    world = bpy.data.worlds.new("Cielo")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.25, 0.5, 0.9, 1)
    bg.inputs["Strength"].default_value = 1.1

    cam_data = bpy.data.cameras.new("Camara")
    cam_data.lens, cam_data.clip_end = 30, 3000
    scene.camera = bpy.data.objects.new("Camara", cam_data)
    root.objects.link(scene.camera)

    # ILUMINACIÓN GLOBAL (EEVEE con trazado de rayos; en Cycles es path tracing)
    scene.render.engine = "BLENDER_EEVEE"
    ee = scene.eevee
    for attr, value in (("use_raytracing", True), ("use_shadows", True), ("use_volumetric_shadows", True),
                        ("volumetric_end", 900.0), ("volumetric_tile_size", "4"),
                        ("volumetric_samples", 96), ("taa_samples", 16)):
        if hasattr(ee, attr):
            setattr(ee, attr, value)
    scene.view_settings.view_transform = "AgX"
    scene.render.resolution_x, scene.render.resolution_y = 1280, 720
    reset_race()


def build_cars(root, mats):
    chrome, glass, rubber, white, red = mats
    base = material("Pintura", (0.5, 0.5, 0.5), 0.28, 0.55, 1.0)
    body = box_mesh("Carroceria", 3, 5.4, 0.8, base, 0.28)
    roof = box_mesh("Techo", 2.45, 1.6, 0.22, base, 0.08)
    wing = box_mesh("Aleron", 3.2, 0.8, 0.16, base, 0.05)
    cabin = box_mesh("Cabina", 2.4, 2.4, 0.85, glass, 0.3)
    prop = box_mesh("Soporte", 0.15, 0.4, 0.6, rubber, 0)
    lamp = box_mesh("Faro", 0.6, 0.1, 0.25, white, 0)
    tail = box_mesh("Piloto", 0.6, 0.1, 0.25, red, 0)
    tyre = cone_mesh("Rueda", 0.68, 0.68, 0.55, rubber, 24)
    rim = box_mesh("Llanta", 0.2, 0.75, 0.58, chrome, 0.03)
    paints = [(0.75, 0.02, 0.01), (0.01, 0.12, 0.8), (0.9, 0.55, 0.0),
              (0.01, 0.4, 0.07), (0.25, 0.02, 0.65), (0.85, 0.2, 0.0)]
    coll = new_collection("Coches", root)
    for n, color in enumerate(paints):
        paint = material("Pintura_%d" % n, color, 0.28, 0.55, 1.0)
        car = bpy.data.objects.new("Coche_%d" % n, None)
        coll.objects.link(car)
        for mesh, loc in ((body, (0, 0, 0.95)), (roof, (0, -0.55, 2.22)), (wing, (0, -2.55, 2.0))):
            o = put(coll, mesh, loc, parent=car)
            o.material_slots[0].link = "OBJECT"
            o.material_slots[0].material = paint
        put(coll, cabin, (0, -0.4, 1.72), parent=car)
        for s in (-1, 1):
            put(coll, prop, (s * 1.1, -2.5, 1.6), parent=car)
            put(coll, lamp, (s * 0.95, 2.72, 1.05), parent=car)
            put(coll, tail, (s * 0.95, -2.72, 1.05), parent=car)
        wheels = []
        for x, y in ((-1.6, 1.75), (1.6, 1.75), (-1.6, -1.75), (1.6, -1.75)):
            hub = bpy.data.objects.new("Eje", None)
            hub.location, hub.parent = (x, y, 0.68), car
            coll.objects.link(hub)
            put(coll, tyre, rot=(0, math.pi / 2, 0), parent=hub)
            put(coll, rim, (math.copysign(0.22, x), 0, 0), parent=hub)
            wheels.append((hub, y > 0))
        CARS.append({"ob": car, "wheels": wheels, "player": n == 0, "n": n})


# ---------------------------------------------------------------- carrera
def reset_race():
    for c in CARS:
        slot = 5 if c["player"] else c["n"] - 1
        k = (-10 - slot // 2 * 10) % N
        off = -4.5 if slot % 2 else 4.5
        pos = P[k] + LEFT[k] * off
        c.update(x=pos.x, y=pos.y, a=math.atan2(-T[k].x, T[k].y), v=0.0, idx=k, total=k - N,
                 lane=off, max=64 if c["player"] else 54 + c["n"] * 1.7, done=0.0, steer=0.0, spin=0.0)
        place(c, 0)
    follow_camera(snap=True)


def place(c, dt):
    c["ob"].location = (c["x"], c["y"], 0)
    c["ob"].rotation_euler.z = c["a"]
    c["spin"] -= c["v"] * dt / 0.68
    for hub, front in c["wheels"]:
        hub.rotation_euler = (c["spin"], 0, c["steer"] * 0.4 if front else 0)


def follow_camera(dt=0.0, snap=False):
    me, cam = CARS[0], bpy.context.scene.camera
    fwd = Vector((-math.sin(me["a"]), math.cos(me["a"]), 0))
    here = Vector((me["x"], me["y"], 0))
    goal = here - fwd * 15 + Vector((0, 0, 7))
    cam.location = goal if snap else cam.location.lerp(goal, 1 - math.exp(-dt * 9))
    cam.rotation_euler = (here + fwd * 9 + Vector((0, 0, 1.5)) - cam.location).to_track_quat("-Z", "Y").to_euler()


def step(c, dt, keys, clock):
    top, boost = c["max"], False
    if c["player"] and not c["done"]:
        gas = bool(keys & {"W", "UP_ARROW"})
        brake = bool(keys & {"S", "DOWN_ARROW"})
        steer = bool(keys & {"A", "LEFT_ARROW"}) - bool(keys & {"D", "RIGHT_ARROW"})
        if "SPACE" in keys:
            boost, gas, top = True, True, 86
    else:
        look = (c["idx"] + 10 + int(c["v"] * 0.3)) % N
        goal = P[look] + LEFT[look] * c["lane"] * 0.8
        d = math.atan2(-(goal.x - c["x"]), goal.y - c["y"]) - c["a"]
        steer = max(-1, min(1, math.atan2(math.sin(d), math.cos(d)) * 3))
        top *= 1 - min(0.32, T[c["idx"]].angle(T[(c["idx"] + 45) % N]) * 0.22)
        if c["done"]:
            top = 30
        gas, brake = c["v"] < top, c["v"] > top + 6
    c["steer"] += (steer - c["steer"]) * min(1, dt * 10)
    v = c["v"]
    if gas and v < top:
        v += (45 if boost else 50 if v < 0 else 28 * (1 - 0.55 * max(0, v) / top)) * dt
    elif v > top:
        v -= 20 * dt
    if brake:
        v -= (55 if v > 0 else 14) * dt
    if not gas and not brake:
        v -= v * 0.45 * dt
    v = max(-16, v)
    sp = abs(v)
    c["a"] += c["steer"] * (2.1 - min(1, sp / 80) * 0.9) * min(1, sp / 14) * (1 if v >= 0 else -1) * dt
    c["x"] -= math.sin(c["a"]) * v * dt
    c["y"] += math.cos(c["a"]) * v * dt
    i = min(((c["idx"] + k) % N for k in range(-14, 15)),
            key=lambda j: (P[j].x - c["x"]) ** 2 + (P[j].y - c["y"]) ** 2)
    delta = (i - c["idx"] + N // 2) % N - N // 2
    c["idx"], c["total"] = i, c["total"] + delta
    lat = (c["x"] - P[i].x) * LEFT[i].x + (c["y"] - P[i].y) * LEFT[i].y
    if abs(lat) > HW + 1 and v > 26:
        v -= (v - 26) * 2.2 * dt
    if abs(lat) > WALL:
        extra = lat - math.copysign(WALL, lat)
        c["x"] -= LEFT[i].x * extra
        c["y"] -= LEFT[i].y * extra
        v *= 1 - 1.5 * dt
    c["v"] = v
    if not c["done"] and c["total"] >= LAPS * N:
        c["done"] = clock


def collide():
    for i, a in enumerate(CARS):
        for b in CARS[i + 1:]:
            dx, dy = b["x"] - a["x"], b["y"] - a["y"]
            d = math.hypot(dx, dy)
            if 0.01 < d < 3.8:
                p = (3.8 - d) / 2 / d
                a["x"] -= dx * p
                a["y"] -= dy * p
                b["x"] += dx * p
                b["y"] += dy * p


def position():
    order = sorted(CARS, key=lambda c: (0, c["done"]) if c["done"] else (1, -c["total"]))
    return order.index(CARS[0]) + 1


class TURBO_OT_drive(bpy.types.Operator):
    bl_idname = "turbo.drive"
    bl_label = "Conducir"

    def invoke(self, context, event):
        if context.area.type != "VIEW_3D":
            self.report({"WARNING"}, "Usa el botón del panel Turbo en la vista 3D")
            return {"CANCELLED"}
        self.area, self.keys, self.clock = context.area, set(), 0.0
        space = context.space_data
        space.region_3d.view_perspective = "CAMERA"
        space.shading.type = "MATERIAL"  # fluido; usa "Renderizado" para ver todo
        space.shading.use_scene_lights = space.shading.use_scene_world = True
        space.overlay.show_overlays = False
        reset_race()
        self.last = time.perf_counter()
        wm = context.window_manager
        self.timer = wm.event_timer_add(1 / 60, window=context.window)
        wm.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type == "ESC":
            context.window_manager.event_timer_remove(self.timer)
            self.area.header_text_set(None)
            self.area.spaces.active.overlay.show_overlays = True
            return {"FINISHED"}
        if event.type == "TIMER":
            now = time.perf_counter()
            dt, self.last = min(0.1, now - self.last), now
            while dt > 0:
                h = min(dt, 1 / 90)
                dt -= h
                self.clock += h
                for c in CARS:
                    step(c, h, self.keys, self.clock)
                    place(c, h)
                collide()
            follow_camera(1 / 60)
            me = CARS[0]
            lap = max(1, min(LAPS, me["total"] // N + 1))
            end = "¡META! " if me["done"] else ""
            self.area.header_text_set("%sPosición %d/6 · Vuelta %d/%d · %.1f s · %d km/h · R reinicia · Esc sale" % (
                end, position(), lap, LAPS, me["done"] or self.clock, abs(me["v"]) * 3.6))
            self.area.tag_redraw()
        elif event.type == "R" and event.value == "PRESS":
            reset_race()
            self.clock = 0.0
        elif event.value == "PRESS":
            self.keys.add(event.type)
        elif event.value == "RELEASE":
            self.keys.discard(event.type)
        return {"RUNNING_MODAL"}


class TURBO_PT_panel(bpy.types.Panel):
    bl_label = "Turbo Circuito"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Turbo"

    def draw(self, context):
        self.layout.operator("turbo.drive", icon="PLAY")


if __name__ == "__main__":
    build()
    for cls in (TURBO_OT_drive, TURBO_PT_panel):
        old = getattr(bpy.types, cls.__name__, None)
        if old:
            bpy.utils.unregister_class(old)
        bpy.utils.register_class(cls)
