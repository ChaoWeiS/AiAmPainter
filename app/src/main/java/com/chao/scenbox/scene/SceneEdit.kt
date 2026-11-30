package com.chao.scenbox.scene

/**
 * Pure scene edits, used by the editor UI. Every edit returns a new
 * [Scene]; nothing mutates in place.
 *
 * Grouping rule (see Grouping.kt): moving / lifting / rotating an island
 * carries its riders with a full rigid transform (yaw + pitch + roll
 * about the island centre). Moving a rider on its own moves only it,
 * and re-derives its parent afterwards — dragging it off an island
 * ungroups it, dropping it on another island re-parents it.
 */
object SceneEdit {

    /** Move one object by [delta]; riders follow if it is a parent. */
    fun move(scene: Scene, objectId: String, delta: Vec3): Scene {
        val obj = scene.objects.firstOrNull { it.id == objectId } ?: return scene
        val moved = obj.copy(position = obj.position + delta)
        return scene.copy(objects = applyParentChange(scene, obj, moved))
    }

    /** Set one object's centre; riders follow if it is a parent. */
    fun setPosition(scene: Scene, objectId: String, position: Vec3): Scene {
        val obj = scene.objects.firstOrNull { it.id == objectId } ?: return scene
        return move(scene, objectId, position - obj.position)
    }

    /** Set one object's size. Riders are not moved by a resize. */
    fun setSize(scene: Scene, objectId: String, size: Vec3): Scene {
        val clamped = Vec3(
            size.x.coerceIn(0.3f, 45f),
            size.y.coerceIn(0.3f, 45f),
            size.z.coerceIn(0.3f, 45f),
        )
        return scene.copy(objects = scene.objects.map {
            if (it.id == objectId) it.copy(size = clamped) else it
        })
    }

    /** Set one object's rotation; riders follow if it is a parent. */
    fun setRotation(scene: Scene, objectId: String, rotation: Euler): Scene {
        val obj = scene.objects.firstOrNull { it.id == objectId } ?: return scene
        val moved = obj.copy(rotation = rotation)
        return scene.copy(objects = applyParentChange(scene, obj, moved))
    }

    /**
     * Replace [before] with [after] in the object list, carrying any
     * riders of [before] along with the full rigid transform.
     */
    private fun applyParentChange(
        scene: Scene,
        before: SceneObject,
        after: SceneObject,
    ): List<SceneObject> {
        val riders = Grouping.descendantsOf(scene, before.id)
        return scene.objects.map { obj ->
            when {
                obj.id == before.id -> after
                obj.id in riders.map { it.id } ->
                    Grouping.transformRider(obj, before, after)
                else -> obj
            }
        }
    }

    /**
     * After a rider was moved on its own, re-derive its parent from
     * where it now rests. Returns the scene with the rider's parentId
     * updated (or cleared if it rests on no island).
     */
    fun reparentRider(scene: Scene, objectId: String): Scene {
        val obj = scene.objects.firstOrNull { it.id == objectId } ?: return scene
        if (obj.kind == ObjectKind.ISLAND) return scene
        val parent = Grouping.computeParent(obj, scene)
        if (parent == obj.parentId) return scene
        return scene.copy(objects = scene.objects.map {
            if (it.id == objectId) it.copy(parentId = parent) else it
        })
    }

    /** How many objects ride on [parentId] (for the inspector badge). */
    fun riderCount(scene: Scene, parentId: String): Int =
        Grouping.descendantsOf(scene, parentId).size
}
