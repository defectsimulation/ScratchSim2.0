import bpy
import numpy as np
import cairo
import random
from PIL import Image, ImageFilter

mask_index = 0

# taken from https://pycairo.readthedocs.io/en/latest/tutorial/pillow.html
def to_pil(surface: cairo.ImageSurface) -> Image:
    format = surface.get_format()
    size = (surface.get_width(), surface.get_height())
    stride = surface.get_stride()

    with surface.get_data() as memory:
        if format == cairo.Format.RGB24:
            return Image.frombuffer(
                "RGB", size, memory.tobytes(), "raw", "BGRX", stride
            )
        elif format == cairo.Format.ARGB32:
            return Image.frombuffer(
                "RGBA", size, memory.tobytes(), "raw", "BGRa", stride
            )
        else:
            raise NotImplementedError(repr(format))

def randomize_scratch_image():
    global mask_index
    #change to /masks/scratch_image_ for usage with the sample synth_datagen.sh script
    mask_path = (
        "./masks/scratch_image_"
        + str(mask_index)
        + ".png"
    )
    mask_index += 1
    original_size = 8192
    width, height = original_size, original_size
    surface = cairo.ImageSurface(cairo.FORMAT_RGB24, width, height)
    ctx = cairo.Context(surface)
    ctx.set_source_rgb(0, 0, 0)
    ctx.rectangle(0, 0, width, height)
    ctx.fill()
    ctx.set_antialias(cairo.ANTIALIAS_BEST)
    ctx.set_source_rgb(1, 1, 1)
    num_scratches = np.random.randint(50, 70)

    for scratch_idx in range(num_scratches):
        
        if random.random() <= 0.95:
            brush_size =  np.random.uniform(2, 3.5)
        else:
            brush_size = np.random.uniform(5, 7)
        
        scratch_sizes = [ "medium1", "medium2", "big1", "big2"]
        weights = [0.305, 0.455, 0.18, 0.05]
        scratch_size = random.choices(scratch_sizes, weights=weights, k=1)[0]
        match scratch_size:
            case "small":
                    scratch_dim = np.array([width / 85, width / 85]) 
                    start_point, end_point = calc_endpoints(scratch_dim, width, height)
                    if random.random() <= 0.25:
                        # generate more pronounced curves
                        control_point_1 = start_point + (end_point - start_point) * 0.20 + np.random.randint(-50, 50, 2)
                        control_point_2 = start_point + (end_point - start_point) * 0.30 + np.random.randint(-60, 60, 2)          
                    else:
                        # generate more subtle curves
                        control_point_1 = start_point + (end_point - start_point) * 0.10 + np.random.randint(-30, 30, 2)
                        control_point_2 = start_point + (end_point - start_point) * 0.24 + np.random.randint(-47, 45, 2)             
            case "medium1":
                    brush_size = np.random.uniform(3, 4)
                    scratch_dim = np.random.randint(width / 75, width / 50, 2)
                    start_point, end_point = calc_endpoints(scratch_dim, width, height)
                    if random.random() < 0.1:
                        control_point_1 = start_point + (end_point - start_point) * 0.33 + np.random.randint(-350, 350, 2)
                        control_point_2 = start_point + (end_point - start_point) * 0.67 + np.random.randint(-150, 150, 2)       
                    else:
                        control_point_1 = start_point + (end_point - start_point) * 0.20 + np.random.randint(-50, 50, 2)
                        control_point_2 = start_point + (end_point - start_point) * 0.30 + np.random.randint(-60, 60, 2)                    
            case "medium2":
                    scratch_dim = np.array([width / 30, width / 30]) 
                    start_point, end_point = calc_endpoints(scratch_dim, width, height)
                    control_point_1 = start_point + (end_point - start_point) * 0.33 + np.random.randint(-350, 350, 2)
                    control_point_2 = start_point + (end_point - start_point) * 0.67 + np.random.randint(-150, 150, 2)  
            case "big1":
                    scratch_dim = np.array([width / 14, width / 14]) 
                    start_point, end_point = calc_endpoints(scratch_dim, width, height)
                    control_point_1 = start_point + (end_point - start_point) * 0.33 + np.random.randint(-350, 0, 2)
                    control_point_2 = start_point + (end_point - start_point) * 0.67 + np.random.randint(0, 500, 2)      
            case "big2":
                    scratch_dim = np.array([width / 7, width / 7]) 
                    start_point, end_point = calc_endpoints(scratch_dim, width, height)
                    control_point_1 = start_point + (end_point - start_point) * 0.20 + np.random.randint(0, 650, 2)
                    control_point_2 = start_point + (end_point - start_point) * 0.67 + np.random.randint(-450, 0, 2)                     
        
        ctx.set_line_width(brush_size)
        ctx.move_to(start_point[0], start_point[1])
        ctx.curve_to(
            control_point_1[0],
            control_point_1[1],
            control_point_2[0],
            control_point_2[1],
            end_point[0],
            end_point[1],
        )
        ctx.stroke()        

    img = to_pil(surface).convert("L")
    img = img.filter(ImageFilter.GaussianBlur(radius=brush_size))
    img = img.resize([4096, 4096], Image.Resampling.LANCZOS)

    img_arr = np.array(img).astype("float")
    arr_max = img_arr.max()
    img_arr = img_arr * 255.0 / arr_max

    img = Image.fromarray(img_arr.astype("uint8"))
    img.save(mask_path)

    image = bpy.data.images.load(mask_path, check_existing=True)
    image.colorspace_settings.name = "Non-Color"

    return image

def calc_endpoints(scratch_dim, width, height):
    angle = np.random.uniform(0, 2 * np.pi) 
    rotation_matrix = np.array([
        [np.cos(angle), -np.sin(angle)],
        [np.sin(angle), np.cos(angle)]
    ])

    direction_vector = rotation_matrix @ scratch_dim
    # calculate valid bounds for starting point 
    min_x = max(0, -direction_vector[0])
    max_x = min(width, width - direction_vector[0])
    min_y = max(0, -direction_vector[1])
    max_y = min(height, height - direction_vector[1])

    start_point = np.array([
        np.random.uniform(min_x, max_x),
        np.random.uniform(min_y, max_y)
    ])
    end_point = start_point + direction_vector
    return start_point, end_point


def randomize_material(random_texture):
    mat = bpy.data.materials["red_scratched_aluminium"]
    mat_carbon = bpy.data.materials["Ferrari_DaytonaSP3_2022Carbon1_Material"]
    mat_chrome =  bpy.data.materials["022_Ferrari_Daytona_SP3_BlackChrome"]

    nodes_carbon = mat_carbon.node_tree.nodes
    nodes_chrome = mat_chrome.node_tree.nodes
    nodes = mat.node_tree.nodes

    scratch_image = randomize_scratch_image()
    shader_node_scratches_image = nodes["scratch_image"]
    shader_node_scratches_image.image = scratch_image

    shader_node_multiply_scratches_strength = nodes["scratch_strength"]
    shader_node_multiply_scratches_strength.inputs[1].default_value = 0.001

    shader_node_mapping_scratches = nodes["scratch_mapping"]
    scratch_scaling = 1
    shader_node_mapping_scratches.inputs["Scale"].default_value = (
        scratch_scaling,
        scratch_scaling,
        scratch_scaling,
    )

    shader_node_mapping_distractor = nodes["dirt_mapping"]
    shader_node_mapping_distractor.inputs["Location"].default_value = (
        random.random(),
        random.random(),
        0.0
    )

    shader_node_dirt_height = nodes["dirt_height"]
    shader_node_dirt_height.inputs[1].default_value = random.uniform(0.0001, 0.00025)

    colour_node = nodes["surface_rgb"]
    roughness_paint = nodes["roughness_paint"]
    roughness_scratch = nodes["roughness_scratch"]
    scratch_saturation = nodes["scratch_saturation"]
    roughness_scratch.inputs[1].default_value, scratch_saturation.inputs[1].default_value, shader_node_multiply_scratches_strength.inputs[1].default_value  = randomize_scratch()
    roughness_dis_surface = nodes["roughness_dis_surface"]
    roughness_dis_surface.color_ramp.elements[0].position = random.choices([lambda:random.uniform(0.1, 0.15), lambda: random.uniform(0.2, 0.25), lambda: random.uniform(0.4, 0.45)], weights=[3, 60, 37], k=1)[0]()

    color_hsv = nodes["color_hsv"]
    color_hsv_carbon = nodes_carbon["color_hsv"]
    color_hsv_chrome = nodes_chrome["color_hsv"]

    hsv_configs = {
    "hsv1": (0.5, 0.830, 1.271),
    "hsv2": (0.541, 0.366, 1),
    "hsv3": (0.560, 0.5, 0.8),
    }
    config = random.choice(list(hsv_configs.keys()))
    h, s, v = hsv_configs[config]
    color_hsv.inputs["Hue"].default_value = h
    color_hsv.inputs["Saturation"].default_value = s
    color_hsv.inputs["Value"].default_value = v

    color_hsv_carbon.inputs["Hue"].default_value = h
    color_hsv_carbon.inputs["Saturation"].default_value = s
    color_hsv_carbon.inputs["Value"].default_value = v

    color_hsv_chrome.inputs["Hue"].default_value = h
    color_hsv_chrome.inputs["Saturation"].default_value = s

    scratch_bg_mask_group = nodes["scratch_bg_mask"]
    scratch_bg_mask_nodes =  scratch_bg_mask_group.node_tree.nodes
    scratch_dirt_density = scratch_bg_mask_nodes["scratch_dirt_density"]
    scratch_dirt_coverage = scratch_bg_mask_nodes["scratch_dirt_coverage"]
    noise_mapping = scratch_bg_mask_nodes["noise_mapping"]
    noise_mapping.inputs["Location"].default_value = (
        random.uniform(-5, 5),
        random.uniform(-5, 5),
        random.uniform(-5, 5),
    )

    dirt_mask_group = nodes["dirt_mask"]
    dirt_mask_nodes = dirt_mask_group.node_tree.nodes
    dist_surface_coverage = dirt_mask_nodes["dist_surface_coverage"]
    dist_density_1 = dirt_mask_nodes["dist_density_1"]
    dist_density_2 = dirt_mask_nodes["dist_density_2"]

    scratch_fringe_group = nodes["scratch_fringe"]
    scratch_fringe_nodes = scratch_fringe_group.node_tree.nodes
    scratch_fringe = scratch_fringe_nodes["scratch_fringe"]
    scratch_fringe.inputs["Scale"].default_value = random.choices([lambda: 0, lambda: random.uniform(0.001, 0.003), lambda: random.uniform(0.0045, 0.005)], weights=[20, 65, 15], k=1)[0]()

    red_shades = [
        #E80610
        (0.806948, 0.001821, 0.005182, 1.000000),
        #CC1E00 - red orange
        (0.603824, 0.012983, 0.000000, 1.000000),
        #690011 - wine red
        (0.141263, 0.000000, 0.005605, 1.000000),
        #660F00 
        (0.132868, 0.004777, 0.000000, 1.000000),
    ]

    red_shades_default = [
        #760201
        (0.181163, 0.000607, 0.000304, 1.000000),
        #820301
        (0.223227, 0.000911, 0.000304, 1.000000),
        #9C0401
        (0.395455, 0.001313, 0.000328, 1.000000),
        (0.270496, 0.001518, 0.0, 1),
        #5C0201 - dark red
        (0.107023, 0.000607, 0.000304, 1.000000),
    ]

    def apply_red_default(colour, roughness):
        color = random.choice(red_shades_default)
        colour.outputs[0].default_value = color

    def apply_red_variation(colour, roughness):
        color = random.choice(red_shades)
        colour.outputs[0].default_value = color

    def apply_random(colour, roughness):
        colour.outputs[0].default_value = list(np.random.rand(3)) + [1]
        roughness.outputs[0].default_value = np.random.rand(1)

    if random_texture:
        apply_random(colour_node, roughness_paint)
    else:
        rand = random.random()
        if rand < 0.04:
            colour_node.outputs[0].default_value = (random.uniform(0.050875, 1), 0.000607, 0.000304, 1.000000)
        elif rand <= 0.37:
            apply_red_variation(colour_node, roughness_paint)
        else:
             apply_red_default(colour_node, roughness_paint)
    
        scratch_dirt_density.color_ramp.elements[0].position = random.choices([lambda: random.uniform(0.33, 0.38), lambda: random.uniform(0.43, 0.47), lambda: random.uniform(0.5, 0.53)], weights=[15, 45, 40], k=1)[0]()
        dirt_factor = random.choices([0.0, 1.0], weights=[30, 70], k=1)[0]
        scratch_dirt_coverage.inputs["Factor"].default_value = dirt_factor
        
        if dirt_factor == 1:
            roughness_scratch.inputs[1].default_value = random.uniform(0.08, 0.11)
            if random.random() <= 0.20:
                scratch_dirt_density.color_ramp.elements[0].position = 0.4
                scratch_saturation.inputs[1].default_value = 0.05
        
        if random.random() <= 0.01:
                roughness_scratch.inputs[1].default_value = random.uniform(0.2, 0.3)

        dist_density_1.color_ramp.elements[0].position = random.choices([lambda: random.uniform(0.25, 0.3), lambda:random.uniform(0.4, 0.47), lambda: random.uniform(0.51, 0.6), lambda: 1.0], weights=[5, 50, 30, 15])[0]()
        dist_surface_coverage.color_ramp.elements[0].position = random.choices([lambda: 0, lambda: random.uniform(0.35, 0.4), lambda: random.uniform(0.4, 0.45), lambda: random.uniform(0.47, 0.5)], weights=[30, 40, 20, 10])[0]()
        #use default scratch profile
        if random.random() <= 0.20:
            scratch_saturation.inputs[1].default_value = 0.05
            roughness_scratch.inputs[1].default_value = 0.15
            scratch_dirt_density.color_ramp.elements[0].position = 0.53

def randomize_scratch():
    roughness_scratch, scratch_saturation, strength = random.uniform(0.2, 0.25), random.uniform(0.044, 0.06), random.uniform(0.0001, 0.0002)
    return roughness_scratch, scratch_saturation, strength