import os
from PIL import Image, ImageEnhance
import torch
import torch.utils.data as data
import torchvision.transforms as transforms
import random
import numpy as np
from glob import glob
import os.path as osp
import pdb
from mypath import Path
import cv2
import copy

# several data augumentation strategies
def cv_random_flip(imgs, label):
    # left right flip
    flip_flag = random.randint(0, 1)
    if flip_flag == 1:
        for i in range(len(imgs)):
            imgs[i] = imgs[i].transpose(Image.FLIP_LEFT_RIGHT)
            label[i] = label[i].transpose(Image.FLIP_LEFT_RIGHT)
    return imgs, label

def randomCrop(imgs, label):
    border = 30
    image_width = imgs[0].size[0]
    image_height = imgs[0].size[1]
    crop_win_width = np.random.randint(image_width - border, image_width)
    crop_win_height = np.random.randint(image_height - border, image_height)
    random_region = (
        (image_width - crop_win_width) >> 1, (image_height - crop_win_height) >> 1, (image_width + crop_win_width) >> 1,
        (image_height + crop_win_height) >> 1)
    
    for i in range(len(imgs)):
        imgs[i] = imgs[i].crop(random_region)
        label[i] = label[i].crop(random_region)
        
    return imgs, label

def randomRotation(imgs, label):
    mode = Image.BICUBIC
    if random.random() > 0.8:
        random_angle = np.random.randint(-15, 15)
        for i in range(len(imgs)):
            imgs[i] = imgs[i].rotate(random_angle, mode)
            label[i] = label[i].rotate(random_angle, mode)
    return imgs, label

def colorEnhance(imgs):
    for i in range(len(imgs)-3):
        bright_intensity = random.randint(5, 15) / 10.0
        imgs[i] = ImageEnhance.Brightness(imgs[i]).enhance(bright_intensity)
        contrast_intensity = random.randint(5, 15) / 10.0
        imgs[i] = ImageEnhance.Contrast(imgs[i]).enhance(contrast_intensity)
        color_intensity = random.randint(0, 20) / 10.0
        imgs[i] = ImageEnhance.Color(imgs[i]).enhance(color_intensity)
        sharp_intensity = random.randint(0, 30) / 10.0
        imgs[i] = ImageEnhance.Sharpness(imgs[i]).enhance(sharp_intensity)
    return imgs

def randomPeper(img):
    for j in range(len(img)):
        imgj = img[j]
        imgj = np.array(imgj)
        noiseNum = int(0.0015 * imgj.shape[0] * imgj.shape[1])

        for i in range(noiseNum):
            randX = random.randint(0, imgj.shape[0] - 1)
            randY = random.randint(0, imgj.shape[1] - 1)

            if random.randint(0, 1) == 0:
                imgj[randX, randY] = 0
            else:
                imgj[randX, randY] = 255
        imgj = Image.fromarray(imgj)
        img[j] = imgj
    return img

def generate_point(img):
    original_size = img.shape
    if img.max() == 0:
        return np.array([0, 0, 0, 0]), original_size
    contours, _ = cv2.findContours(img, cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)

    contour = max(contours, key=cv2.contourArea)
    (x, y, w, h) = cv2.boundingRect(contour)
    box = [x, y, x+w, y+h]

    return np.array(box), original_size


class VideoDataset(data.Dataset):
    def __init__(self, dataset='MoCA', trainsize=352, input_length=10, fsampling_rate=1, split='TrainDataset_per_sq'):
        self.trainsize = trainsize
        self.input_length = input_length
        self.fsampling_rate = fsampling_rate
        self.image_list = []
        self.gt_list = []
        self.extra_info = []
        self.imagetotal = 0

        if dataset == 'CAD2016':
            root = Path.db_root_dir('CAD2016')
            img_format = '*.png'
            for scene in os.listdir(osp.join(root)):
                images = sorted(glob(osp.join(root, scene, 'frames', img_format)))
                gts = sorted(glob(osp.join(root, scene, 'pseudo', '*.png')))

                frames_to_end = self.fsampling_rate * (self.input_length - 1)

                for i in range(len(images) - frames_to_end):
                    self.extra_info += [(scene, i)]  # scene and frame_id
                    self.gt_list.append(gts[i:i + frames_to_end + 1:self.fsampling_rate])
                    self.image_list.append(images[i:i + frames_to_end + 1:self.fsampling_rate])

        elif dataset == 'MoCA':
            root = Path.db_root_dir('MoCA')
            img_format = '*.jpg'
            data_root = osp.join(root, split)

            for scene in sorted(os.listdir(osp.join(data_root))):
                images = None
                if split == 'MoCA-Video-Test' or split == 'MoCA-Video-Train':
                    images = sorted(glob(osp.join(data_root, scene, 'Frame', img_format)))
                elif split == 'TrainDataset_per_sq':
                    images = sorted(glob(osp.join(data_root, scene, 'Imgs', img_format)))
                gts = sorted(glob(osp.join(data_root, scene, 'GT', '*.png')))
                self.imagetotal += len(images)
                frames_to_end = self.fsampling_rate * (self.input_length - 1)

                for i in range(len(images) - frames_to_end):
                    self.extra_info += [(scene, i)]  # scene and frame_id
                    self.gt_list.append(gts[i:i + frames_to_end + 1:self.fsampling_rate])
                    self.image_list.append(images[i:i + frames_to_end + 1:self.fsampling_rate])

        # transforms
        self.img_transform = transforms.Compose([
            transforms.Resize((self.trainsize, self.trainsize)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        self.transform = transforms.Compose([
            transforms.Resize((self.trainsize, self.trainsize)),
            transforms.ToTensor()])
        print("image_list:{}".format(len(self.image_list)))
        print("gt_list:{}".format(len(self.gt_list)))
        print("imagetotal:{}".format(self.imagetotal))

    def __getitem__(self, index):
        imgs = []
        gts  = []
        names= []
        IMG = None
        LABEL = None
        index = index % len(self.image_list)

        for i in range(len(self.image_list[index])):
            imgs += [self.rgb_loader(self.image_list[index][i])]
            gts += [self.binary_loader(self.gt_list[index][i])]
            names += [self.image_list[index][i].split('/')[-1]]

        scene = self.image_list[index][0].split('/')[-3]

        imgs, gts = cv_random_flip(imgs, gts)
        imgs, gts = randomCrop(imgs, gts)
        imgs, gts = randomRotation(imgs, gts)
        imgs = colorEnhance(imgs)
        gts = randomPeper(gts)

        for i in range(len(imgs)):
            imgs[i] = self.img_transform(imgs[i])
            gts[i] = self.transform(gts[i])
        # print("scene:{}".format(scene))
        # print("img:{}".format(imgs[0].shape))
        # print("gt:{}".format(gts[0].shape))
        for idx, (img, label) in enumerate(zip(imgs, gts)):
            if IMG is not None:
                IMG[idx, :, :, :] = img
                LABEL[idx, :, :, :] = label
            else:
                IMG = torch.zeros(len(imgs), *(img.shape))
                LABEL = torch.zeros(len(imgs), *(label.shape))
                IMG[idx, :, :, :] = img
                LABEL[idx, :, :, :] = label


        return IMG, LABEL

    def rgb_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('RGB')

    def binary_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('L')

    def __len__(self):
        return len(self.image_list)


# dataloader for training
def get_loader(dataset, batchsize, trainsize, window_length, train_split='TrainDataset_per_sq',
    shuffle=True, num_workers=2, pin_memory=True):
    dataset = VideoDataset(dataset, trainsize, window_length, split=train_split)
    
    data_loader = data.DataLoader(dataset=dataset,
                                  batch_size=batchsize,
                                  shuffle=shuffle,
                                  num_workers=num_workers,
                                  pin_memory=pin_memory)
    return data_loader


class test_dataset:
    def __init__(self, dataset='MoCA', split='TestDataset_per_sq', testsize=256):  ##window是3？
        self.testsize = testsize
        self.image_list = []
        self.gt_list = []

        if dataset == 'CAD2016':    
            root = Path.db_root_dir('CAD2016')
            img_format = '*.png'

            for scene in os.listdir(osp.join(root)):
                images = sorted(glob(osp.join(root, scene, 'frames', img_format)))
                gts = sorted(glob(osp.join(root, scene, 'pseudo', '*.png')))
                
                begin_frame = 2
                for i in range(begin_frame, len(images)):
                    self.gt_list += [ gts[i] ]
                    self.image_list += [ [images[i-2], 
                                       images[i-1], 
                                       images[i]] ]

        else: 
            root = Path.db_root_dir('MoCA')
            img_format = '*.jpg'
            data_root = osp.join(root, split)

            for scene in sorted(os.listdir(osp.join(data_root))):
                images = None
                if split=='MoCA-Video-Test' or split=='MoCA-Video-Train':
                    images = sorted(glob(osp.join(data_root, scene, 'Frame', img_format)))
                elif split=='TestDataset_per_sq':
                    images = sorted(glob(osp.join(data_root, scene, 'Imgs', img_format)))
                gts = sorted(glob(osp.join(data_root, scene, 'GT', '*.png')))

                begin_frame = 2
                for i in range(begin_frame, len(images)):
                    self.gt_list += [ gts[i] ]
                    self.image_list += [ [images[i-2], 
                                       images[i-1], 
                                       images[i]] ]

        # transforms
        self.img_transform = transforms.Compose([
            transforms.Resize((self.testsize, self.testsize)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        self.transform = transforms.Compose([
            transforms.ToTensor()])
        self.img_sam_transform = transforms.Compose([
            transforms.Resize((self.testsize, self.testsize)),
            transforms.ToTensor()])

        self.index = 0
        self.size = len(self.gt_list)

    def load_data(self):
        imgs = []

        for i in range(len(self.image_list[self.index])):
            imgs += [self.rgb_loader(self.image_list[self.index][i])]
            imgs[i] = self.img_transform(imgs[i]).unsqueeze(0)
            
        scene = self.image_list[self.index][-1].split('/')[-3]  
        name = self.image_list[self.index][-1].split('/')[-1]
        gt = self.binary_loader(self.gt_list[self.index])
        gt = self.transform(gt)
        
        # points, original_size = generate_point(np.array(gt[0, :, :] * 255).astype(np.uint8))
        # points = points / (original_size[1], original_size[0], original_size[1], original_size[0])
        
        self.index += 1
        self.index = self.index % self.size
    
        return imgs, gt, name, scene

    def rgb_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('RGB')

    def binary_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('L')
            
    def ycbcr_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('YCbCr')
            
    def __len__(self):
        return self.size
    
class EvalDataset(data.Dataset):
    def __init__(self, img_root, label_root):
        
        self.image_path, self.label_path = [], []
        
        lst_pred = sorted(os.listdir(img_root))
        for l in lst_pred:
            self.image_path.append(osp.join(img_root, l))
            self.label_path.append(osp.join(label_root, 'GT', l))

    def __getitem__(self, item):
        pred = Image.open(self.image_path[item]).convert('L')
        gt = Image.open(self.label_path[item]).convert('L')
        if pred.size != gt.size:
            pred = pred.resize(gt.size, Image.BILINEAR)
        img_name = self.image_path[item]

        return pred, gt, img_name

    def __len__(self):
        return len(self.image_path)

class test_dataset_long:
    def __init__(self, dataset='MoCA', split='TestDataset_per_sq',
                input_length=10, fsampling_rate=1, testsize=352):
        self.input_length = input_length
        self.fsampling_rate = fsampling_rate
        self.image_list = []
        self.extra_info = []
        self.gt_list = []
        self.testsize = testsize
        self.img_num = 0
        self.dataset = dataset

        if dataset == 'CAD2016':
            root = Path.db_root_dir('CAD2016')
            img_format = '*.png'

            data_root = root

            for scene in os.listdir(osp.join(data_root)):
                images = sorted(glob(osp.join(data_root, scene, 'frames', img_format)))
                gts = sorted(glob(osp.join(data_root, scene, 'groundtruth', '*.png')))

                clip_size = self.input_length
                skip_size = self.input_length
                out = False

                video_len = len(gts)
                images_len = len(images)
                for i in range(0, video_len):
                    clip_im = []
                    clip_gt = []
                    indices = list(range(i * clip_size, min(i * clip_size + clip_size * (self.fsampling_rate), images_len), self.fsampling_rate))
                    if len(indices) < clip_size:
                        continue
                    for j in indices:
                        clip_im.append(images[j])
                        clip_gt.append(gts[i])
                        self.img_num += 1

                    self.image_list.append(clip_im)
                    self.gt_list.append(clip_gt)

                # add last one
                # for i in range(video_len - 1, video_len - self.input_length - 2, -fsampling_rate):
                #     clip_gt = []
                #     clip_im = []
                #     indices = list(
                #         range(i, min(i + clip_size * (self.fsampling_rate), video_len), self.fsampling_rate))
                #     if len(indices) < clip_size:
                #         continue
                #     for j in indices:
                #         clip_im.append(images[j])
                #         clip_gt.append(gts[j])
                #     self.image_list.append(clip_im)
                #     self.gt_list.append(clip_gt)

                # add first one
                # clip_im = []
                # indices = list(range(self.input_length, -1, -self.fsampling_rate))
                # for j in indices:
                #     clip_im.append(images[j])
                # self.image_list.append(clip_im)

        elif dataset == 'MoCA':
            root = Path.db_root_dir('MoCA')
            img_format = '*.jpg'

            data_root = osp.join(root, split)

            for scene in os.listdir(osp.join(data_root)):
                images = sorted(glob(osp.join(data_root, scene, 'Imgs', img_format)))
                gts = sorted(glob(osp.join(data_root, scene, 'GT', '*.png')))

                clip_size = self.input_length
                skip_size = self.input_length
                out = False

                video_len = len(images)
                for i in range(0, video_len, skip_size):
                    clip_im = []
                    clip_gt = []
                    indices = list(range(i, min(i + clip_size * (self.fsampling_rate), video_len), self.fsampling_rate))
                    if len(indices) < clip_size:
                        continue
                    for j in indices:
                        clip_im.append(images[j])
                        clip_gt.append(gts[j])
                        self.img_num += 1
                    self.image_list.append(clip_im)
                    self.gt_list.append(clip_gt)

                # add last one
                # for i in range(video_len - 1, video_len - self.input_length - 2, -fsampling_rate):
                #     clip_gt = []
                #     clip_im = []
                #     indices = list(
                #         range(i, min(i + clip_size * (self.fsampling_rate), video_len), self.fsampling_rate))
                #     if len(indices) < clip_size:
                #         continue
                #     for j in indices:
                #         clip_im.append(images[j])
                #         clip_gt.append(gts[j])
                #     self.image_list.append(clip_im)
                #     self.gt_list.append(clip_gt)

                # add first one
                # clip_im = []
                # indices = list(range(self.input_length, -1, -self.fsampling_rate))
                # for j in indices:
                #     clip_im.append(images[j])
                # self.image_list.append(clip_im)

        if len(self.image_list) == 0:
            raise
        # transforms
        self.transform = transforms.Compose([
            transforms.Resize((self.testsize, self.testsize)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        self.gt_transform = transforms.ToTensor()

        self.index = 0
        self.size = len(self.image_list)

    def load_data(self):
        imgs = []
        names= []
        gts = []
        IMG = None
        GT = None
        GT_Name = None

        # forward
        # print("image_list{}".format(len(self.image_list[self.index])))
        # print("gt_list{}".format(len(self.gt_list[self.index])))

        for i in range(len(self.image_list[self.index])):
            imgs += [self.rgb_loader(self.image_list[self.index][i])]
            names += [self.image_list[self.index][i].split('/')[-1]]
            gts += [self.binary_loader(self.gt_list[self.index][i])]

        if self.dataset == "CAD2016":
            GT_Name = self.gt_list[self.index][0].split('/')[-1].split('_')[0]

        for i in range(len(imgs)):
            imgs[i] = self.transform(imgs[i]).unsqueeze(0)
            #imgs[i] = self.transform(imgs[i])
            gts[i] = self.gt_transform(gts[i]).unsqueeze(0)
            #gts[i] = self.gt_transform(gts[i])
        
        #imgs = imgs.unsqueeze(0)
        #gts = gts.unsqueeze(0)

        scene = self.image_list[self.index][0].split('/')[-3]

        self.index += 1
        self.index = self.index % self.size

        for idx, (img, gt) in enumerate(zip(imgs, gts)):
            if IMG is not None:
                IMG[idx, :, :, :] = img
                GT[idx, :, :, :] = gt
            else:
                IMG = torch.zeros(len(imgs), *(img.shape))
                GT = torch.zeros(len(imgs), *(gt.shape))
                IMG[idx, :, :, :] = img
                GT[idx, :, :, :] = gt
        IMG = IMG.transpose(0, 1)
        GT = GT.transpose(0, 1)
        return IMG, GT, names, scene, GT_Name

    def rgb_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('RGB')

    def binary_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('L')
    def __len__(self):
        return self.size