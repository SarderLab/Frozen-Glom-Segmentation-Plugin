import os
import numpy as np
from PIL import Image
import tiffslide as openslide
import tifffile as ti
import random
import pandas as pd
import itertools
from scipy.ndimage.morphology import binary_fill_holes
from skimage.color import rgb2hsv
from skimage.filters import gaussian
from czifile import CziFile
from .xml_to_mask_6 import xml_to_mask
import lxml.etree as ET
import time
import torch

#
def write_minmax_to_xml(xml_path, tree=None, time_buffer=10, get_absolute_max=False):
    # function to write min and max verticies to each region

    # parse xml and get root
    if tree == None: tree = ET.parse(xml_path)
    root = tree.getroot()

    try:
        if get_absolute_max:
            # break the try statement
            X_max = 0
            Y_max = 0
            raise ValueError

        # has the xml been modified to include minmax
        modtime = np.float64(root.attrib['modtime'])
        # has the minmax modified xml been changed?
        assert os.path.getmtime(xml_path) < modtime + time_buffer

    except:

        for Annotation in root.findall("./Annotation"): # for all annotations
            annotationID = Annotation.attrib['Id']

            for Region in Annotation.findall("./*/Region"): # iterate on all region

                for Vert in Region.findall("./Vertices"): # iterate on all vertex in region
                    Xs = []
                    Ys = []
                    for Vertex in Vert.findall("./Vertex"): # iterate on all vertex in region
                        # get points
                        Xs.append(np.int32(np.float64(Vertex.attrib['X'])))
                        Ys.append(np.int32(np.float64(Vertex.attrib['Y'])))

                    # find min and max points
                    Xs = np.array(Xs)
                    Ys = np.array(Ys)

                    if get_absolute_max:
                        # get the biggest point in annotation
                        if Xs != [] and Ys != []:
                            X_max = max(X_max, np.max(Xs))
                            Y_max = max(Y_max, np.max(Ys))

                    else:
                        # modify the xml
                        Vert.set("Xmin", "{}".format(np.min(Xs)))
                        Vert.set("Xmax", "{}".format(np.max(Xs)))
                        Vert.set("Ymin", "{}".format(np.min(Ys)))
                        Vert.set("Ymax", "{}".format(np.max(Ys)))

        if get_absolute_max:
            # return annotation max point
            return (X_max,Y_max)

        else:
            # modify the xml with minmax region info
            root.set("modtime", "{}".format(time.time()))
            xml_data = ET.tostring(tree, pretty_print=True)
            #xml_data = Annotations.toprettyxml()
            f = open(xml_path, 'w')
            f.write(xml_data.decode())
            f.close()



def decode_output(maskpart,bordercrop,indices,dim_y,dim_x,offsetx,offsety):

    batch_size = maskpart.shape[0]
    region_size = maskpart.shape[1]


    # cropped_length = int(region_size - bordercrop)

    cropped_part = np.zeros((batch_size,region_size,region_size))
    cropped_indices = []

    for q in range(batch_size):

        temppart = maskpart[q,:,:]

        if batch_size > 1:
            i = indices[q][0]
            j = indices[q][1]
        else:
            i = indices[0]
            j = indices[1]


        yEnd = min(dim_y+offsety,i+region_size)
        xEnd = min(dim_x+offsetx,j+region_size)

        xLen=xEnd-j
        yLen=yEnd-i

        dxS=j
        dyS=i
        dxE=j+xLen
        dyE=i+yLen

        if dxE != dim_x:
            temppart[:,-int(bordercrop/2):]=0
        if dyE != dim_y:
            temppart[-int(bordercrop/2):,:]=0

        if dxS != offsetx:
            temppart[:,:int(bordercrop/2)]=0
        if dyS != offsety:
            temppart[:int(bordercrop/2),:]=0

        dyE-=offsety
        dyS-=offsety
        dxS-=offsetx
        dxE-=offsetx

        temppart = np.expand_dims(temppart,0)
        cropped_part[q,:,:]
        cropped_part = cropped_part.astype(np.uint8)
        cropped_indices.append((dyS,dyE,dxS,dxE))

    return cropped_part,cropped_indices

def crop_output(maskpart,cropped_indices,index,dim_x,dim_y,region_size,bordercrop):

    maskpart = maskpart[index,:,:]
    indices = cropped_indices[index]

    dyS = indices[0].item()
    dyE = indices[1].item()
    dxS = indices[2].item()
    dxE = indices[3].item()

    if dyE - dyS < region_size:
        maskpart = maskpart[:(dyE-dyS),:]
        dyE = dim_x
    # else:
    #     maskpart = maskpart[:int(region_size-(bordercrop/2)),:]
    #     dyE = dyE - int(bordercrop/2)
    if dxE - dxS < region_size:
        maskpart = maskpart[:,:int((dxE-dxS))]
        dxE = dim_y
    # else:
    #     maskpart = maskpart[:,:int(region_size-(bordercrop/2))]
    #     dxE = dxE - int(bordercrop/2)

    # maskpart = maskpart[int(bordercrop/2):,int(bordercrop/2):]

    # dyS = dyS + int(bordercrop/2)
    # dxS = dxS + int(bordercrop/2)

    return maskpart,(dyS,dyE,dxS,dxE)

def get_wsi_patch_pred(file_path, downsample, y_start, x_start, patch_size):
    downsample = random.choice(downsample)
    wsi=openslide.OpenSlide(file_path)

    l_dims = wsi.level_dimensions
    level = wsi.get_best_level_for_downsample(downsample+0.1)
    level_downsample = wsi.level_downsamples[level]
    scale_factor = downsample/level_downsample
    patch_width = int(round(patch_size*scale_factor))

    region = wsi.read_region((x_start,y_start), level, (patch_width,patch_width))
    if scale_factor > 0:
        region = region.resize((patch_size,patch_size),resample=1)

    region = np.array(region)[:,:,:3]

    return region,x_start,y_start,patch_width,patch_size

def get_wsi_patch(file_path,downsample,flag_semi=False,split ="val",n_classes=2,patch_size=769):

    # profiler = cProfile.Profile()
    # profiler.enable()
    downsample = random.choice(downsample)
    class_num = n_classes


    if file_path[-3:] == 'svs':

        wsi=openslide.OpenSlide(file_path)

        l_dims = wsi.level_dimensions

        level = wsi.get_best_level_for_downsample(downsample+0.1)
        level_dims = l_dims[level]
        level_downsample = wsi.level_downsamples[level]
        max_y,max_x = wsi.dimensions

    elif file_path[-3:] == 'tif':

        level = 0
        level_downsample = 1
        wsi = openslide.OpenSlide(file_path)
        max_y,max_x = wsi.dimensions

    else:
        ext = file_path.split('.')[-1]
        print(f'Unrecognized file extension: {ext}')
        exit()

    if flag_semi:
        class_num=0
    else:
        class_num = int(round(np.random.uniform(low=0,high=class_num-1)))
        # class_num=0

    slide_nm = (file_path.split('/')[-1])[:-4]

    #
    y_s = 0#40170
    y_e = 0#58325
    x_s = 0
    x_e = 0#10000

    # class_num=0
    t1 = time.time()

    # print(f"CLASS: {class_num}")

    # with torch.autograd.profiler.record_function("DataLoader Get Coordinates"):
    done = False

    while True:
        scale_factor = downsample/level_downsample
        patch_width = int(round(patch_size*scale_factor))

        if class_num != 0:

            nm = file_path[:-4] + '_Registered_' + str(class_num)+'.csv'

            if not os.path.exists(nm):
                class_num = int(round(np.random.uniform(low=1,high=class_num-1)))
                msk_nm = file_path[:-4] + '.xml'

                if os.path.exists(msk_nm):
                    tree = ET.parse(msk_nm)
                    root = tree.getroot()
                    write_minmax_to_xml(msk_nm, tree)


                    while True:

                        class_pick = int(round(np.random.uniform(low=2.0,high=6.4)))

                        locations = []

                        Verts = root.findall("./Annotation[@Id='{}']/*/*/Vertices".format(class_pick))

                        # while True:

                        if len(Verts)>0:
                            for Vert in Verts:
                                Xmin = np.int32(Vert.attrib['Xmin'])
                                Ymin = np.int32(Vert.attrib['Ymin'])
                                Xmax = np.int32(Vert.attrib['Xmax'])
                                Ymax = np.int32(Vert.attrib['Ymax'])
                                locations.append([Xmin,Xmax,Ymin,Ymax])


                            location = random.choice(locations)
                            half_patch = (patch_width*level_downsample/2)
                            x_noise = np.random.uniform(low=-half_patch,high=half_patch)
                            y_noise = np.random.uniform(low=-half_patch,high=half_patch)

                            y_start = int(round(np.random.uniform(low=location[0],high=location[1])-half_patch+x_noise))
                            x_start = int(round(np.random.uniform(low=location[2],high=location[3])-half_patch+y_noise))
                            #just switched these
                        else:
                            half_patch = (patch_width*level_downsample/2)
                            x_start = int(round(np.random.uniform(low=0,high=max_x-(half_patch*2))))
                            y_start = int(round(np.random.uniform(low=0,high=max_y-(half_patch*2))))

                        if (x_start not in range(x_s-patch_width,x_e)) or (y_start not in range(y_s-patch_width,y_e)):
                            break

                else:
                    # print(nm)
                    half_patch = (patch_width*level_downsample/2)
                    x_start = int(round(np.random.uniform(low=0,high=max_x-(half_patch*2))))
                    y_start = int(round(np.random.uniform(low=0,high=max_y-(half_patch*2))))

            else:
                annots = pd.read_csv(nm).to_numpy()[:,1:]
                VertsX = annots[:,0]
                VertsY = annots[:,1]


                if VertsX.shape[0] > 0:
                    while True:
                        location=np.random.choice(VertsX.shape[0])

                        half_patch = (patch_width*level_downsample/2)
                        x_noise = np.random.uniform(low=-half_patch, high=half_patch)
                        y_noise = np.random.uniform(low=-half_patch, high=half_patch)

                        x_start = int(VertsX[location] - half_patch + x_noise)
                        y_start = int(VertsY[location] - half_patch + x_noise)

                        # if split=="val":

                            # if (x_start in range(x_s-patch_width,x_e)) and (y_start in range(y_s-patch_width,y_e)):
                            #     break
                        # else:
                        if (x_start not in range(x_s-patch_width,x_e)) or (y_start not in range(y_s-patch_width,y_e)):
                            break
                else:
                    class_num=0
        if class_num==0:

            tn = get_tn(wsi,file_path)

            VertsX,VertsY = np.where(tn>0)
            while True:
            # try:
                location = np.random.choice(VertsX.shape[0])
                # exit()

                # except:
                    # plt.imshow(tn)
                half_patch = (patch_width*level_downsample/2)
                x_noise = np.random.uniform(low=-half_patch, high=half_patch)
                y_noise = np.random.uniform(low=-half_patch, high=half_patch)
                VertX = VertsX[location]*16
                VertY = VertsY[location]*16
                x_start = int(VertX - half_patch + x_noise)
                y_start = int(VertY - half_patch + y_noise)


                if (x_start not in range(x_s-patch_width,x_e)) or (y_start not in range(y_s-patch_width,y_e)):
                    break

        t2 = time.time()
        if x_start < 0:
            x_start=0
        if y_start < 0:
            y_start=0

        if x_start + patch_width >= max_x:
            x_start = max_x-patch_width
        if y_start + patch_width >= max_y:
            y_start = max_y-patch_width

        # with torch.autograd.profiler.record_function("DataLoader read region"):

        try:
            region = wsi.read_region((y_start,x_start), level, (patch_width,patch_width))
        except:
            print(f'Couldnt read region for: {slide_nm}')
            region = np.zeros((patch_width,patch_width,4)).astype(np.uint8)
            region = Image.fromarray(region)

        if scale_factor > 0:
            region = region.resize((patch_size,patch_size),resample=1)
        region = np.array(region)[:,:,:3]
        region = Image.fromarray(region)#

        return region,x_start,y_start,patch_width,patch_size

def get_wsi_patch_old(file_path,downsample,flag_semi=False,split ="val",n_classes=2,patch_size=769):

    # profiler = cProfile.Profile()
    # profiler.enable()
    downsample = random.choice(downsample)
    class_num = n_classes


    if file_path[-3:] == 'svs':

        wsi=openslide.OpenSlide(file_path)

        l_dims = wsi.level_dimensions

        level = wsi.get_best_level_for_downsample(downsample+0.1)
        level_dims = l_dims[level]
        level_downsample = wsi.level_downsamples[level]
        max_y,max_x = wsi.dimensions

    elif file_path[-3:] == 'tif':

        level = 0
        level_downsample = 1

    else:
        ext = file_path.split('.')[-1]
        print(f'Unrecognized file extension: {ext}')
        exit()

    if flag_semi:
        class_num=0
    else:
        class_num = int(round(np.random.uniform(low=0,high=class_num-1)))
        # class_num=0

    slide_nm = (file_path.split('/')[-1])[:-4]


    #
    y_s = 0#40170
    y_e = 0#58325
    x_s = 0
    x_e = 0#10000

    # class_num=0
    t1 = time.time()

    # with torch.autograd.profiler.record_function("DataLoader Get Coordinates"):

    while True:
        # print('is this working?')
        scale_factor = downsample/level_downsample
        patch_width = int(round(patch_size*scale_factor))

        # print(f'Level_dims: {l_dims}, Dimensions: ({max_y},{max_x}),Level_Downsample: {level_downsample}, scale_factor: {scale_factor}, patch_width: {patch_width}, patch_size: {patch_size}')
        # exit()


        if class_num != 0:

            # nm = file_path.split('.svs')[0] + '_Registered_' + str(class_num)+'.csv'
            nm = file_path[:-4] + '_Registered_' + str(class_num)+'.csv'
            if not os.path.exists(nm):
                class_num = int(round(np.random.uniform(low=1,high=class_num-1)))
                continue
            annots = pd.read_csv(nm).to_numpy()[:,1:]
            VertsX = annots[:,0]
            VertsY = annots[:,1]


            if VertsX.shape[0] > 0:
                while True:
                    location=np.random.choice(VertsX.shape[0])

                    half_patch = (patch_width*level_downsample/2)
                    x_noise = np.random.uniform(low=-half_patch, high=half_patch)
                    y_noise = np.random.uniform(low=-half_patch, high=half_patch)

                    x_start = int(VertsX[location] - half_patch + x_noise)
                    y_start = int(VertsY[location] - half_patch + x_noise)

                    # if split=="val":

                        # if (x_start in range(x_s-patch_width,x_e)) and (y_start in range(y_s-patch_width,y_e)):
                        #     break
                    # else:
                    if (x_start not in range(x_s-patch_width,x_e)) or (y_start not in range(y_s-patch_width,y_e)):
                        break
            else:
                class_num=0
        if class_num==0:

            if not flag_semi:
                tn = get_tn(wsi,file_path)
                # plt.imshow(tn)


                # while True:
                    # x_start = int(np.random.uniform(low=0,high=max_x))
                    # y_start = int(np.random.uniform(low=0,high=max_y))
                VertsX,VertsY = np.where(tn>0)
                while True:
                # try:
                    location = np.random.choice(VertsX.shape[0])
                    # exit()

                    # except:
                        # plt.imshow(tn)
                    half_patch = (patch_width*level_downsample/2)
                    x_noise = np.random.uniform(low=-half_patch, high=half_patch)
                    y_noise = np.random.uniform(low=-half_patch, high=half_patch)
                    VertX = VertsX[location]*16
                    VertY = VertsY[location]*16
                    x_start = int(VertX - half_patch + x_noise)
                    y_start = int(VertY - half_patch + y_noise)

                    # if split=="val":

                        # if (x_start in range(x_s-patch_width,x_e)) and (y_start in range(y_s-patch_width,y_e)):
                        #     break
                    # else:
                    if (x_start not in range(x_s-patch_width,x_e)) or (y_start not in range(y_s-patch_width,y_e)):
                        break
            else:

                msk_nm = file_path[:-4] + '.xml'

                if os.path.exists(msk_nm):
                # print(msk_nm)
                    tree = ET.parse(msk_nm)
                    root = tree.getroot()

                    write_minmax_to_xml(msk_nm, tree)

                    class_pick = int(round(np.random.uniform(low=2.5,high=6.4)))
                    # if class_pick==4:
                    #     class_pick+=1
                    # class_pick = 3
                    locations = []

                    Verts = root.findall("./Annotation[@Id='{}']/*/*/Vertices".format(class_pick))

                    if len(Verts)>0:
                        for Vert in Verts:
                            Xmin = np.int32(Vert.attrib['Xmin'])
                            Ymin = np.int32(Vert.attrib['Ymin'])
                            Xmax = np.int32(Vert.attrib['Xmax'])
                            Ymax = np.int32(Vert.attrib['Ymax'])
                            locations.append([Xmin,Xmax,Ymin,Ymax])


                        location = random.choice(locations)
                        half_patch = (patch_width*level_downsample/2)
                        x_noise = np.random.uniform(low=-half_patch,high=half_patch)
                        y_noise = np.random.uniform(low=-half_patch,high=half_patch)

                        y_start = int(round(np.random.uniform(low=location[0],high=location[1])-half_patch+x_noise))
                        x_start = int(round(np.random.uniform(low=location[2],high=location[3])-half_patch+y_noise))

                    else:

                        x_start = int(round(np.random.uniform(low=0,high=max_x)))
                        y_start = int(round(np.random.uniform(low=0,high=max_y)))
                else:
                    tn = get_tn(wsi,file_path)

                    # while True:
                        # x_start = int(np.random.uniform(low=0,high=max_x))
                        # y_start = int(np.random.uniform(low=0,high=max_y))

                    VertsX,VertsY = np.where(tn>0)

                    while True:
                        location = np.random.choice(VertsX.shape[0])
                        half_patch = (patch_width*level_downsample/2)
                        x_noise = np.random.uniform(low=-half_patch, high=half_patch)
                        y_noise = np.random.uniform(low=-half_patch, high=half_patch)
                        VertX = VertsX[location]*16
                        VertY = VertsY[location]*16
                        x_start = int(VertX - half_patch + x_noise)
                        y_start = int(VertY - half_patch + y_noise)


                    # print(x_start)
                    # print(y_start)


                        # if split=="val":

                            # if (x_start in range(x_s-patch_width,x_e)) and (y_start in range(y_s-patch_width,y_e)):
                            #     break
                        # else:
                        if (x_start not in range(x_s-patch_width,x_e)) or (y_start not in range(y_s-patch_width,y_e)):
                            break
        t2 = time.time()
        if x_start < 0:
            x_start=0
        if y_start < 0:
            y_start=0

        if x_start + patch_width >= max_x:
            x_start = max_x-patch_width
        if y_start + patch_width >= max_y:
            y_start = max_y-patch_width


        # with torch.autograd.profiler.record_function("DataLoader read region"):

        try:
            region = wsi.read_region((y_start,x_start), level, (patch_width,patch_width))
        except:
            print(slide_nm)
            region = np.zeros((patch_width,patch_width,4)).astype(np.uint8)
            region = Image.fromarray(region)

        if scale_factor > 0:
            region = region.resize((patch_size,patch_size),resample=1)
        region = np.array(region)[:,:,:3]
        region = Image.fromarray(region)#

        return region,x_start,y_start,patch_width,patch_size

def replace_file_extension(file_path, new_extension):
    # Split the file path into directory, base filename, and extension
    directory, filename_with_extension = os.path.split(file_path)
    filename, current_extension = os.path.splitext(filename_with_extension)

    # Replace the current extension with the new one
    new_filename = filename + new_extension

    # Join the directory and the new filename to get the new file path
    new_file_path = os.path.join(directory, new_filename)

    return new_file_path


def get_wsi_label(file_path,x_start,y_start,patch_width,patch_size,flag_semi=False):


    if flag_semi:
        mask = np.zeros((patch_size,patch_size))
        mask = Image.fromarray(mask)
    else:
        mask = np.squeeze(ti.imread(file_path)[x_start:x_start+patch_width,y_start:y_start+patch_width])
        mask = mask.astype(np.uint8)

        # if np.sum(mask) == 0:
            # mask[0:20,0:20] = 1

        # if os.path.exists(file_path.split('_Registered.tif')[0] + '_ignore.tif'):
        #     ignored = ti.imread(file_path.split('_Registered.tif')[0] + '_ignore.tif')[x_start:x_start+patch_width,y_start:y_start+patch_width]
        #     mask[ignored == 0] = 255# ignore_1 = >0->255, ignore_2 = ==0-> 255

        mask = Image.fromarray(mask)
        mask = mask.resize((patch_size,patch_size),resample=0)

    return mask


def get_tn(wsi,file_path):

    if os.path.exists(file_path[:-4]+'_MASK_imas.png'):
        binary = np.array(Image.open(file_path[:-4]+'_MASK_imas.png'))
        binary = binary > 0
    else:

        # if file_path[-3:] == 'svs':
        y,x = wsi.dimensions
            # try:
            #     thumbIm = np.array(wsi.get_thumbnail((int(y/16),int(x/16))))
            # except:
        thumbIm = wsi.read_region((0,0), 0, (y,x))
        # elif file_path[-3:] == 'tif':

            # thumbIm =


        thumbIm = thumbIm.resize((int(y/16),int(x/16)),resample=1)
        thumbIm = np.array(thumbIm)[:,:,0:3]
        hsv=rgb2hsv(thumbIm)
        g=gaussian(hsv[:,:,1],3)
        binary=(g>0.05).astype('bool')
        binary=binary_fill_holes(binary)
        binary_save = 255*np.uint8(binary)
        binary_save = Image.fromarray(binary_save)
        binary_save.save(file_path[:-4]+'_MASK_imas.png')

    return binary


def create_and_filter_combinations(vector1, vector2,thumbIm,offsetx,offsety,dim_x,dim_y,region_size,resRatio,all_cfg):
    # Create array of all combinations
    combinations = list(itertools.product(vector1, vector2))

    hsv=rgb2hsv(thumbIm)
    g=gaussian(hsv[:,:,1],5)
    binary=(g>0.05).astype('bool')
    binary=binary_fill_holes(binary)

    # Apply check and filter combinations
    filtered_combinations = [comb for comb in combinations if check_condition(comb,binary,offsetx,offsety,dim_x,dim_y,region_size,resRatio,all_cfg)]


    return filtered_combinations

def check_condition(combination,binary,offsetx,offsety,dim_x,dim_y,region_size,resRatio,all_cfg):
    # Define your specific check condition here
    # Return True if the combination satisfies the condition, False otherwise
    # For example, let's assume we want to keep combinations where the sum is greater than 10
    j = combination[0]
    i = combination[1]

    # y_s = 40170
    # x_e = 10000

    yEnd = min(dim_y+offsety,i+region_size)#28000
    xEnd = min(dim_x+offsetx,j+region_size)#58000
    yStart_small = int(np.round((i-offsety)/resRatio))
    yStop_small = int(np.round(((yEnd-offsety))/resRatio))
    xStart_small = int(np.round((j-offsetx)/resRatio))
    xStop_small = int(np.round(((xEnd-offsetx))/resRatio))
    box_total=(xStop_small-xStart_small)*(yStop_small-yStart_small)
    check = np.sum(binary[yStart_small:yStop_small,xStart_small:xStop_small])>(0.01*box_total)

    if not all_cfg["predictions"].get("rm_background"):
        check=True

    return check


def get_num_patches_pred(file_path, cfg, all_cfg, save_mask=False):
    file_open = open(file_path,'r')
    lines = file_open.readlines()
    wsi = lines[0]
    wsi = wsi.rstrip('\n')

    region_size = cfg["region_size"]
    step = cfg["step_size"]

    extsplit = os.path.splitext(wsi)
    basename = extsplit[0]
    extname = extsplit[-1]

    if extname=='.czi':
        slide=CziFile(wsi)
    else:
        slide=openslide.OpenSlide(wsi)

    if extname=='.scn':
        dim_y=int(slide.properties['openslide.bounds-height'])
        dim_x=int(slide.properties['openslide.bounds-width'])
        offsetx=int(slide.properties['openslide.bounds-x'])
        offsety=int(slide.properties['openslide.bounds-y'])
        # print(dim_x,dim_y,offsetx,offsety)
    elif extname=='.czi':
        bbox = slide.get_mosaic_bounding_box()
        dim_x = bbox.w
        dim_y = bbox.h
        offsetx=bbox.x
        offsety=bbox.y
    else:
        dim_x,dim_y=slide.dimensions
        offsetx=0
        offsety=0

    index_y=np.array(range(offsety,dim_y+offsety,step))
    index_x=np.array(range(offsetx,dim_x+offsetx,step))

    if extname=='.czi':
        fullSize = (bbox.h,bbox.w)
        resRatio = 12
        ds_1=fullSize[0]/resRatio
        ds_2=fullSize[1]/resRatio
        thumbIm=np.squeeze(slide.read_mosaic(C=0,Z=0,scale_factor=1./resRatio))
        # del slide
    else:
        fullSize=slide.level_dimensions[0]
        resRatio= 8
        ds_1=fullSize[0]/resRatio
        ds_2=fullSize[1]/resRatio
        thumbIm = slide.read_region((0,0), 0, (fullSize[0],fullSize[1]))
        thumbIm = thumbIm.resize((int(ds_1),int(ds_2)),resample=1)
        thumbIm = np.array(thumbIm)[:,:,0:3]

        if save_mask and not os.path.exists(wsi[:-4]+'_MASK_imas.png'):

            hsv=rgb2hsv(thumbIm)
            g=gaussian(hsv[:,:,1],2)
            binary=(g>0.05).astype('bool')
            binary=binary_fill_holes(binary)

            binary_save = 255*np.uint8(binary)
            binary_save = Image.fromarray(binary_save)
            binary_save.save(wsi[:-4]+'_MASK_imas.png')

    combos = create_and_filter_combinations(index_x,index_y,thumbIm,offsetx,offsety,dim_x,dim_y,region_size,resRatio,all_cfg)
    n_sup = len(combos)

    return n_sup,combos
