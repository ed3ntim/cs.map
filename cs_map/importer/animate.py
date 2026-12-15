# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Props that move in the game (fans, flags, cloth): the model's animation
as a looping armature action. One armature data-block and one action per
model, shared by its objects."""

import bpy
import numpy as np
from mathutils import Matrix

from ..source2 import animation, model

LINEAR = 1      # keyframe_points interpolation


def _armature(name, bind, scale):
    """Armature with one parentless bone per model bone, rest = bind pose."""
    data = bpy.data.armatures.new(name)
    obj = bpy.data.objects.new(name, data)
    scene = bpy.context.scene
    scene.collection.objects.link(obj)
    view = bpy.context.view_layer
    active = view.objects.active
    view.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    for bone, m in bind.items():
        eb = data.edit_bones.new(bone)
        eb.head, eb.tail = (0.0, 0.0, 0.0), (0.0, 0.1, 0.0)
        m = m.copy()
        m[:3, 3] *= scale
        eb.matrix = Matrix(m)
    bpy.ops.object.mode_set(mode="OBJECT")
    view.objects.active = active
    scene.collection.objects.unlink(obj)
    return obj


def _action(name, seq, bind, scale, scene):
    """Looping action: every moving bone's pose relative to its rest pose."""
    action = bpy.data.actions.new(name)
    slot = action.slots.new("OBJECT", name)
    bag = action.layers.new("Animation").strips.new(type="KEYFRAME").channelbag(slot, ensure=True)
    fps = scene.render.fps / scene.render.fps_base
    for bone, frames in seq.matrices.items():
        rest = np.linalg.inv(bind[bone])
        basis = rest @ frames
        if np.abs(basis - basis[0]).max() < 1e-5 and np.abs(basis[0] - np.identity(4)).max() < 1e-5:
            continue
        quats = np.array([Matrix(m[:3, :3].tolist()).to_quaternion() for m in basis])
        for i in range(1, len(quats)):          # shortest way between keys
            if quats[i] @ quats[i - 1] < 0.0:
                quats[i] *= -1.0
        at = np.arange(len(basis)) * fps / seq.fps + scene.frame_start
        path = f'pose.bones["{bpy.utils.escape_identifier(bone)}"].'
        for prop, values in (("rotation_quaternion", quats), ("location", basis[:, :3, 3] * scale)):
            for axis in range(values.shape[1]):
                fc = bag.fcurves.new(path + prop, index=axis)
                fc.keyframe_points.add(len(at))
                fc.keyframe_points.foreach_set("co", np.stack((at, values[:, axis]), 1).astype(np.float32).ravel())
                fc.keyframe_points.foreach_set("interpolation", np.full(len(at), LINEAR, np.int32))
                fc.modifiers.new("CYCLES")
                fc.update()
    return action, slot


def _vertex_groups(obj, weights, names):
    """Weights of the model's vertices, written once per mesh."""
    bones, w = weights
    for i, name in enumerate(names):
        group = None
        hits = (bones == i) & (w > 0.0)
        for row in np.nonzero(hits.any(1))[0]:
            group = group or obj.vertex_groups.new(name=name)
            group.add([int(row)], float(w[row][hits[row]].sum()), "ADD")


def model_weights(res, flat, indices):
    """Bone index into the model skeleton and weight per vertex of the mesh
    built from these draw calls."""
    data = res.kv("DATA")
    table, starts = list(data.get("m_remappingTable") or []), list(data.get("m_remappingTableStarts") or [])
    bones, weights = [], []
    for i in indices:
        mesh, dc = flat[i]
        b, w = model.skin_weights(mesh, dc)
        if not len(b):
            continue
        if table and mesh.index < len(starts):
            b = np.array(table)[np.minimum(b + starts[mesh.index], len(table) - 1)]
        bones.append(b)
        weights.append(w)
    return np.concatenate(bones), np.concatenate(weights)


def animate(res, flat, objects, sequence_name, scale, loop=False):
    """Animate ``objects`` ([(object, draw call indices)]) of one model.
    ``loop``: the entity loops the sequence even if it is not a loop.
    Returns the armature objects (none if the model has no such loop)."""
    seq = animation.sequence(res, sequence_name)
    if seq is None or not (seq.looping or loop) or len(next(iter(seq.matrices.values()))) < 2:
        return []
    bind = model.bone_matrices(res.kv("DATA"))
    names = list(bind)
    scene = bpy.context.scene
    base = _armature(f"{objects[0][0].name} Bones", bind, scale)
    action, slot = _action(f"{objects[0][0].name} {seq.name}", seq, bind, scale, scene)
    done, out = set(), []
    for obj, indices in objects:
        if obj.data not in done:
            done.add(obj.data)
            _vertex_groups(obj, model_weights(res, flat, indices), names)
        arm = base if not out else bpy.data.objects.new(base.name, base.data)
        arm.parent = obj                # follows the prop when it is moved
        for col in obj.users_collection:
            col.objects.link(arm)
        arm.hide_viewport = arm.hide_select = True
        arm.animation_data_create()
        arm.animation_data.action = action
        arm.animation_data.action_slot = slot
        obj.modifiers.new("Animation", "ARMATURE").object = arm
        out.append(arm)
    return out


def follow(child, arm, bone):
    """``child`` moves with ``bone`` of ``arm`` (an entity on a parent
    attachment): Child Of with the bone's rest as inverse, so it stays
    where it was placed at rest."""
    if bone not in arm.data.bones:
        return None
    con = child.constraints.new("CHILD_OF")
    con.name = "Attachment"
    con.target, con.subtarget = arm, bone
    rest = arm.parent.matrix_world @ arm.matrix_parent_inverse @ arm.matrix_basis if arm.parent else arm.matrix_world
    con.inverse_matrix = (rest @ arm.data.bones[bone].matrix_local).inverted()
    return con
