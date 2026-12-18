import blenderproc as bproc
import numpy as np
import bpy
import sys
import os
from skimage import measure, morphology
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import argparse
from bpy_extras import mesh_utils
from mathutils import Vector
from blenderproc.python.utility.Utility import Utility
import json
from collections import defaultdict
import colorsys
from pathlib import Path
from PIL import Image
import colorsys
import random
from scipy.spatial.distance import cdist

sys.path.append(os.path.dirname(bpy.data.filepath))
import genMaterial

# Bproc debug support for VSCode
# only works with blenderproc run 
DEBUG = False

if DEBUG:
    import debugpy
    debugpy.listen(5678)
    debugpy.wait_for_client()
## END DEBUG
USE_CPU = True
SCRATCH_CLUSTER_SETTINGS = {
    "min_frag_area": 7,
    "max_gap": 5,
    "min_cluster_area": 30,
}

def create_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--blend_file", dest="blend_path", type=str, required=True)
    parser.add_argument(
        "--cc_material_path", dest="cc_material_path", type=str, required=True
    )
    parser.add_argument(
        "--resolution", dest="resolution", nargs=2, type=int, default=[640, 640]
    )
    parser.add_argument("--runs", dest="runs", type=int, default=1)
    parser.add_argument("--frames", dest="frames", type=int, default=1)
    parser.add_argument("--random_texture", dest="random_texture", action="store_true")
    parser.add_argument("--random_background", dest="random_background", action="store_true")
    parser.add_argument(
        "--setup",
        dest="setup_type",
        type=str,
        choices=["tripod", "random"],
        default="tripod",
    )
    parser.add_argument("--length", dest="length", type=float, required=True)
    return parser



#@author T. Kleist
def enable_aov_output(
    defect_name: str,
    output_dir: str = None,
    file_prefix: str = None,
    output_key: str = None,
    binarize: bool = True,
    threshold: float = 0,
):
    aov_name = defect_name + "_map"
    if output_dir is None:
        output_dir = Utility.get_temporary_directory()
    if file_prefix is None:
        file_prefix = f"{aov_name}_"
    if output_key is None:
        output_key = aov_name

    view_layer = bpy.context.view_layer
    if aov_name not in [aov.name for aov in view_layer.aovs]:
        aov = view_layer.aovs.add()
        aov.name = aov_name
    else:
        aov = next(a for a in view_layer.aovs if a.name == aov_name)
    aov.type = "VALUE"

    bpy.context.scene.render.use_compositing = True
    bpy.context.scene.use_nodes = True
    tree = bpy.context.scene.node_tree
    links = tree.links

    render_layer_node = Utility.get_the_one_node_with_type(
        tree.nodes, "CompositorNodeRLayers"
    )
    if aov_name not in render_layer_node.outputs:
        raise RuntimeError(
            f"AOV '{aov_name}' ist im Render-Layers-Node nicht vorhanden. "
            f"Verfügbar: {[o.name for o in render_layer_node.outputs]}"
        )
    final_output = render_layer_node.outputs[aov_name]

    if binarize:
        greater = tree.nodes.new("CompositorNodeMath")
        greater.operation = "GREATER_THAN"
        greater.inputs[1].default_value = threshold
        links.new(final_output, greater.inputs[0])
        final_output = greater.outputs["Value"]

    combine_color = tree.nodes.new("CompositorNodeCombineColor")
    combine_color.mode = "HSV"
    links.new(final_output, combine_color.inputs[2])

    output_file = tree.nodes.new("CompositorNodeOutputFile")
    output_file.base_path = output_dir
    output_file.format.file_format = "OPEN_EXR"
    output_file.format.color_depth = "32"
    output_file.file_slots.values()[0].path = file_prefix
    links.new(combine_color.outputs["Image"], output_file.inputs["Image"])

    Utility.add_output_entry(
        {
            "key": output_key,
            "path": os.path.join(output_dir, file_prefix) + "%04d" + ".exr",
            "version": "2.0.0",
            "trim_redundant_channels": True,
        }
    )

def initiate():
    bproc.init()
    if USE_CPU:
        bproc.renderer.set_render_devices(use_only_cpu=True)
    else:
        bproc.renderer.set_render_devices(
            desired_gpu_device_type=["CUDA"],
            # adjust number of available GPUs
            desired_gpu_ids=[0]
        )
    
    enable_aov_output("scratch_clear", binarize=False)
    enable_aov_output("scratch", binarize=False)

    bproc.camera.set_resolution(args.resolution[0], args.resolution[1])
    bproc.camera.set_intrinsics_from_blender_params(
        lens=np.deg2rad(61.23544725), lens_unit="FOV", clip_start=0.001, clip_end=2
    )


def create_obj(blend_path, real_length):
    objects = bproc.loader.load_blend(path=blend_path, data_blocks=["objects"])
    materials = bproc.loader.load_blend(path=blend_path, data_blocks=["materials"], name_regrex="white_leather")
    root = bproc.filter.one_by_attr(objects, "name", "root")
    paint = bproc.filter.one_by_attr(objects, "name", "Paint_Geo_lodA")
    paint_mat = paint.blender_obj.material_slots
    white_bg = bproc.material.convert_to_materials(materials)
    obj_bound_box = bproc.filter.one_by_attr(objects, "name", "Carbon2_Geo_lodA").get_bound_box(local_coords=True)
 
    bpy_obj = root.blender_obj
    bpy.context.view_layer.objects.active = bpy_obj
    bpy_obj.select_set(True)
    root.set_name("Object of interest")
    bpy.ops.object.origin_set(type="ORIGIN_GEOMETRY", center="BOUNDS")
 
    obj_length = 2 * np.max(obj_bound_box)
    obj_scale = real_length / obj_length
    root.set_scale([obj_scale, obj_scale, obj_scale])
    obj_reach = np.linalg.norm(obj_bound_box[0]) * obj_scale
    bpy_obj.cycles.use_adaptive_subdivision = True
 
    for mat_slot in paint_mat:
        bproc_mat = bproc.material.convert_to_materials([mat_slot.material])[0]
        paint.set_material(mat_slot.slot_index, bproc_mat)
 
    # set selection to paint again
    bpy.ops.object.mode_set(mode='OBJECT')
    bpy.context.view_layer.objects.active = bpy_obj
    bpy_obj.select_set(True)
    return root, paint, obj_reach, white_bg


def sample_object_pose(obj: bproc.types.MeshObject, obj_reach):
    current_rotation = obj.blender_obj.rotation_euler

    new_rotation = (
        current_rotation.x,
        current_rotation.y,
        np.random.uniform(0, 2 * np.pi)
    )
    obj.set_rotation_euler(new_rotation)
    new_location = np.random.uniform(
        low=[-0.3 + obj_reach, -0.6 + obj_reach],
        high=[0.3 - obj_reach, 0.6 - obj_reach],
    )
    obj.set_location(np.append(new_location, 0))

def find_island(islands, poly_idx):
    for island_index, island in enumerate(islands):
        for idx in island:
            if idx == poly_idx:
                return island_index
    return None  

def get_island_distance(islands: list, index_a: int, index_b: int):
    
    if index_a == index_b:
        return 0

    boundary_coord_a = islands[index_a]["boundary_coordinates"]    
    boundary_coord_b = islands[index_b]["boundary_coordinates"]    

    min_distance = float(np.min(cdist(boundary_coord_a,boundary_coord_b,metric="euclidean")))
    return min_distance

def get_boundary_coordinates(region):
    local_mask = np.asarray(region.image, dtype=bool)
    erosion_mask = ndi.binary_erosion(
        local_mask,
        structure=np.ones((3, 3), dtype=bool),
        border_value=0,
    )
    local_boundary_mask = local_mask & ~erosion_mask
    boundary_coordinates = np.argwhere(local_boundary_mask).astype(np.float64)
    boundary_coordinates += np.asarray(region.bbox[:2],dtype=np.float64,)
    return boundary_coordinates

accepted_cluster_id = 0

def cluster_fragments(mask, min_frag_area, max_gap, min_cluster_area,) -> np.ndarray:
   
    mask = np.asarray(mask, dtype=bool)
    source_labels = measure.label(mask,connectivity=2)
    source_regions = measure.regionprops(source_labels)
    islands = []

    for region in source_regions:
        area = int(region.area)
        if area < min_frag_area:
            continue
        coordinates = np.asarray(region.coords,dtype=np.int32)
        boundary_coordinates = get_boundary_coordinates(region)
        islands.append(
            {
                "source_label": int(region.label),
                "area": area,
                "coordinates": coordinates,
                "boundary_coordinates": boundary_coordinates,
            }
        )

    output_labels = np.zeros(mask.shape,dtype=np.int32)
    if not islands:
        return output_labels

    remaining_islands = set(range(len(islands)))
    next_seed = min(remaining_islands,key=lambda index: islands[index]["source_label"])

    while remaining_islands:
        if next_seed not in remaining_islands:
            next_seed = min(remaining_islands,key=lambda index: islands[index]["source_label"])
        current_cluster = [next_seed]
        remaining_islands.remove(next_seed)
        distance_to_cluster = {
            candidate: get_island_distance(islands, next_seed, candidate)
            for candidate in remaining_islands
        }
        next_seed = None
        while remaining_islands:
            nearest_island = min(
                remaining_islands,
                key=lambda candidate: (
                    distance_to_cluster[candidate],
                    islands[candidate]["source_label"],
                )
            )
            nearest_distance = distance_to_cluster[nearest_island]
            if nearest_distance > max_gap:
                next_seed = nearest_island
                break
            current_cluster.append(nearest_island)
            remaining_islands.remove(nearest_island)
            distance_to_cluster.pop(nearest_island, None)
            for candidate in remaining_islands:
                distance_via_new_island = get_island_distance(
                    islands,
                    nearest_island,
                    candidate
                )
                distance_to_cluster[candidate] = min(
                    distance_to_cluster[candidate],
                    distance_via_new_island
                )

        total_cluster_area = sum(
            islands[index]["area"]
            for index in current_cluster
        )
        if total_cluster_area >= min_cluster_area:
            global accepted_cluster_id
            accepted_cluster_id += 1
            for island_index in current_cluster:
                coordinates = islands[island_index]["coordinates"]
                output_labels[
                    coordinates[:, 0],
                    coordinates[:, 1],
                ] = accepted_cluster_id

        if remaining_islands and next_seed is None:
            next_seed = min(
                remaining_islands,
                key=lambda index: islands[index]["source_label"]
            )
    return output_labels

def group_by_clear_id(clear_labels, visible_mask, **grouping_parameters):
    result = np.zeros(clear_labels.shape, dtype=np.int32)
    source_ids = np.unique(clear_labels[visible_mask])
    source_ids = source_ids[source_ids != 0]

    for source_id in source_ids:
        local_mask = visible_mask & (clear_labels == source_id)
        local_clusters = cluster_fragments(
            local_mask,
            **grouping_parameters,
        )
        result |= local_clusters
    return result

# @author: T. Kleist
def aov_to_scalar_map(aov_map: np.ndarray) -> np.ndarray:
    result = np.asarray(aov_map, dtype=np.float32)

    if result.ndim == 3:
        result = result[..., 0]
    if result.ndim != 2:
        raise ValueError(
            f"Die AOV-Map muss HxW oder HxWxC sein, erhalten: {result.shape}"
        )
    return np.nan_to_num(
        result,
        nan=0.0,
        posinf=1.0,
        neginf=0.0,
    )

parser = create_parser()
args = parser.parse_args()
initiate()    
obj, paint, obj_reach, white_bg = create_obj(args.blend_path, args.length)

if(args.random_background):
    bg_textures = bproc.loader.load_ccmaterials(args.cc_material_path)
else:
    if(len(white_bg) == 0):
        raise ValueError("Missing white background texture. Please provide valid texture and load it accordingly in create_obj.")    
    bg_textures = white_bg    

room_planes = [
    bproc.object.create_primitive("PLANE", scale=[0.3, 0.6, 1]),
    bproc.object.create_primitive(
        "PLANE",
        scale=[0.3, 0.3, 1],
        location=[0, -0.6, 0.3],
        rotation=[-1.570796, 0, 0],
    ),
    bproc.object.create_primitive(
        "PLANE",
        scale=[0.3, 0.3, 1],
        location=[0, 0.6, 0.3],
        rotation=[1.570796, 0, 0],
    ),
    bproc.object.create_primitive(
        "PLANE",
        scale=[0.3, 0.6, 1],
        location=[0.3, 0, 0.3],
        rotation=[0, -1.570796, 0],
    ),
    bproc.object.create_primitive(
        "PLANE",
        scale=[0.3, 0.6, 1],
        location=[-0.3, 0, 0.3],
        rotation=[0, 1.570796, 0],
    ),
]
for plane in room_planes:
    plane.enable_rigidbody(
        False,
        collision_shape="BOX",
        mass=1.0,
        friction=100.0,
        linear_damping=0.99,
        angular_damping=0.99,
    )

# sample light color and strenght from ceiling
area_light_1 = bproc.types.Light(light_type="AREA", name="area_light_1")
area_light_2 = bproc.types.Light(light_type="AREA", name="area_light_2")
area_light_1.set_location([0.25, -0.5, 1.27])
area_light_2.set_location([0.25, 0.5, 1.27])
area_light_1_blend = area_light_1.blender_obj
area_light_2_blend = area_light_2.blender_obj
area_light_1_blend.data.shape = "RECTANGLE"
area_light_2_blend.data.shape = "RECTANGLE"
area_light_1_blend.data.size = 0.5
area_light_1_blend.data.size_y = 0.08
area_light_2_blend.data.size = 0.5
area_light_2_blend.data.size_y = 0.08

for run in range(args.runs):
    genMaterial.randomize_material(args.random_texture)

    sample_object_pose(obj, obj_reach)
    bpy.context.view_layer.update()

    h = 0.0 if np.random.random() < 0.5 else np.random.uniform(0.42, 0.5)
    s = np.random.uniform(0.0, 0.3)
    v = 1.0
    rgb = colorsys.hsv_to_rgb(h, s, v)

    area_light_1.set_color(rgb)
    area_light_2.set_color(rgb)
    area_light_1.set_energy(np.random.randint(20, 80))
    area_light_2.set_energy(np.random.randint(20, 80))

    # assign texture to room planes
    random_bg_texture = np.random.choice(bg_textures)
    for plane in room_planes:
        plane.replace_materials(random_bg_texture)
    
    mesh_obj = paint.blender_obj.to_mesh()
    all_islands = mesh_utils.mesh_linked_uv_islands(mesh_obj)
    paint_islands = []
    # find correct islands for corresponding polygon index
    # directions are denoted in the direction of travel
    #
    # left door
    paint_islands.append(find_island(all_islands, 28008))
    # right door
    paint_islands.append(find_island(all_islands, 7070))
    # right fender
    paint_islands.append(find_island(all_islands, 3030))
    # left fender
    paint_islands.append(find_island(all_islands, 5181))
    # upper hood
    paint_islands.append(find_island(all_islands, 27154))
    # lower hood
    paint_islands.append(find_island(all_islands, 9029))
    # side panel left
    paint_islands.append(find_island(all_islands, 26638))
    # side panel right
    paint_islands.append(find_island(all_islands, 25722))
    # rear 
    paint_islands.append(find_island(all_islands, 14083))
    # rear spoiler
    paint_islands.append(find_island(all_islands, 22205))

    obj_world_matrix = obj.blender_obj.matrix_world
    obj_rot_matrix = obj.get_rotation_mat()
    selected_polys = [mesh_obj.polygons[idx] for isl_idx in paint_islands for idx in all_islands[isl_idx]]
    areas = [selected_poly.area for selected_poly in selected_polys]
    p = np.array(areas) / sum(areas)
    flat_forbidden_indices = []
    for sublist in all_islands:
        for island in sublist:
            if island not in paint_islands:
                flat_forbidden_indices.append(island)

    forbidden_polys = [mesh_obj.polygons[idx] for idx in flat_forbidden_indices]

    for i in range(args.frames):
        fits = False
        while fits == False:
            fits = True
            poly = np.random.choice(selected_polys, p=p)

            vertex_coords = [mesh_obj.vertices[idx].co for idx in poly.vertices]
            vector_a = vertex_coords[1] - vertex_coords[0]
            vector_c = vertex_coords[2] - vertex_coords[1]

            dim_1_mult = np.random.random()
            dim_2_mult = np.random.random()

            spot_on_a = vertex_coords[0] + vector_a * dim_1_mult
            spot_on_c = vertex_coords[2] + vector_c * dim_1_mult

            final_spot_local = spot_on_a + (spot_on_c - spot_on_a) * dim_2_mult

            final_spot = obj_world_matrix @ final_spot_local

            cam_location = None
            if args.setup_type == "random":
                normal = obj_rot_matrix @ poly.normal

                x_val = normal[0]
                y_val = normal[1]

                angle = np.rad2deg(np.arctan2(y_val, x_val))

                azimuth_borders = [angle - 20, angle + 20]

                for idx in range(2):
                    if azimuth_borders[idx] > 180:
                        azimuth_borders[idx] -= 360
                    elif azimuth_borders[idx] < -180:
                        azimuth_borders[idx] += 360

                cam_location = bproc.sampler.shell(
                    center=final_spot,
                    radius_min=0.02,
                    radius_max=0.05,
                    elevation_min=30,
                    elevation_max=90,
                    azimuth_min=min(azimuth_borders),
                    azimuth_max=max(azimuth_borders),
                )
            elif args.setup_type == "tripod":
                cam_height = np.random.uniform(0.12, 0.13)
                cam_location = bproc.sampler.disk(
                    center=final_spot, radius=0.03, sample_from="disk"
                )
                cam_location[2] = cam_height

            cam_rotation = bproc.camera.rotation_from_forward_vec(
                forward_vec=final_spot - Vector(cam_location)
            )

            cam_pose = bproc.math.build_transformation_mat(cam_location, cam_rotation)

            # Check if camera is inside room
            if abs(cam_location[0]) > 0.3:
                fits = False
            if abs(cam_location[1]) > 0.6:
                fits = False

            obj_bvh_tree = paint.create_bvh_tree()
            if not bproc.camera.perform_obstacle_in_view_check(
                cam2world_matrix=cam_pose,
                proximity_checks={"min": 0.01},
                bvh_tree=obj_bvh_tree,
            ):
                fits = False

            bproc.camera.add_camera_pose(cam2world_matrix=cam_pose, frame=i)
            frustum_close = bproc.camera.get_camera_frustum(
                clip_start=0.001, clip_end=0.01, frame=i
            )
            cam_points = np.append(arr=frustum_close, values=[cam_location], axis=0)
            # Check if camera is inside object
            for cam_point in cam_points:
                relative_cam_point = obj_world_matrix.inverted() @ Vector(cam_point)
                _, closest, normal, _ = paint.blender_obj.closest_point_on_mesh(
                    relative_cam_point
                )
                cam_to_closest = closest - Vector(relative_cam_point)
                if cam_to_closest.dot(normal) >= 0:
                    fits = False

       
    data = bproc.renderer.render(
        load_keys={"colors", "scratch_map", "scratch_clear_map"}
    )

    instance_segmaps = []
    instance_attribute_maps = []

    for frame in range(args.frames):
        scratch_clear_raw = aov_to_scalar_map(data["scratch_clear_map"][frame])
        height, width = scratch_clear_raw.shape
        current_attribute_maps = []
        current_instance_map = np.zeros((height, width),dtype=np.uint32)
        annotation_idx = 1
        scratch_clear_mask = scratch_clear_raw >= 0.02
        scratch_map = aov_to_scalar_map(data["scratch_map"][frame])
        scratch_mask = scratch_map >= 0.25

        clear_labels = measure.label(scratch_clear_mask,connectivity=2).astype(np.int32)
        
        for island in measure.regionprops(clear_labels):
            if island.area < 45:
                clear_labels[clear_labels == island.label] = 0

        cluster_labels = group_by_clear_id(clear_labels, scratch_mask, **SCRATCH_CLUSTER_SETTINGS)

        for cluster in measure.regionprops(cluster_labels):
            cluster_mask = cluster_labels == cluster.label
            current_instance_map[cluster_mask] = annotation_idx
            current_attribute_maps.append(
                {
                    "idx": annotation_idx,
                    "category_id": 1,
                    "name": "scratch",
                }
            )
            annotation_idx += 1
        instance_attribute_maps.append(current_attribute_maps)
        instance_segmaps.append(current_instance_map)

    bproc.writer.write_coco_annotations(
        #change to /output for usage with the sample synth_datagen.sh script
        "./output",
        instance_segmaps=instance_segmaps,
        instance_attribute_maps=instance_attribute_maps,
        colors=data["colors"],
        color_file_format="JPEG",
        mask_encoding_format="rle",
        indent=4,
    )

    bproc.utility.reset_keyframes()
