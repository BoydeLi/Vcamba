import os
import sys
import cv2
from tqdm import tqdm
import metrics
import json
import argparse
import numpy as np


def eval(parser, dataset):
    args = parser.parse_args()

    FM = metrics.Fmeasure_and_FNR()
    WFM = metrics.WeightedFmeasure()
    SM = metrics.Smeasure()
    EM = metrics.Emeasure()
    MAE = metrics.MAE()

    model = args.model
    gt_root = args.GT_root
    pred_root = args.pred_root

    gt_root = os.path.join(gt_root, dataset)
    if dataset == "MoCA-Mask":
        gt_root = os.path.join(gt_root, 'TestDataset_per_sq')
    else:
        gt_root = os.path.join(gt_root, 'CamouflagedAnimalDataset')

    pred_root = os.path.join(pred_root, dataset)

    scenes = sorted(os.listdir(pred_root))

    dice_total = 0
    iou_total = 0
    total_len = 0
    for scene in scenes:
        pred_path = os.path.join(pred_root, scene)
        gt_path = os.path.join(gt_root, scene, "GT")
        if dataset == "MoCA-Mask":
            gt_path = os.path.join(gt_root, scene, "GT")
        else:
            gt_path = os.path.join(gt_root, scene, "groundtruth")

        gt_name_list = sorted(os.listdir(pred_path))
        total_len += len(gt_name_list)

        for gt_name in tqdm(gt_name_list, total=len(gt_name_list)):
            gt_image_path = os.path.join(gt_path, gt_name)
            pred_image_path = os.path.join(pred_path, gt_name)
            print(gt_image_path)
            print(pred_image_path)
            gt = cv2.imread(gt_image_path, cv2.IMREAD_GRAYSCALE)
            pred = cv2.imread(pred_image_path, cv2.IMREAD_GRAYSCALE)

            if gt.shape != pred.shape:
                cv2.imwrite(os.path.join(pred_root, gt_name), cv2.resize(pred, gt.shape[::-1]))
                pred = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)

            FM.step(pred=pred, gt=gt)
            WFM.step(pred=pred, gt=gt)
            SM.step(pred=pred, gt=gt)
            EM.step(pred=pred, gt=gt)
            MAE.step(pred=pred, gt=gt)
            curDice, curIou = evaluate_dice_iou(pred=pred, target=gt)
            dice_total += curDice
            iou_total += curIou

    fm = FM.get_results()[0]['fm']
    wfm = WFM.get_results()['wfm']
    sm = SM.get_results()['sm']
    em = EM.get_results()['em']
    mae = MAE.get_results()['mae']
    fnr = FM.get_results()[1]
    model_r = str(args.model)
    Smeasure_r = str(sm.round(3)) ##保留三位小数
    Wmeasure_r = str(wfm.round(3))
    MAE_r = str(mae.round(3))
    adpEm_r = str(em['adp'].round(3))
    meanEm_r = str('-' if em['curve'] is None else em['curve'].mean().round(3))
    maxEm_r = str('-' if em['curve'] is None else em['curve'].max().round(3))
    adpFm_r = str(fm['adp'].round(3))
    meanFm_r = str(fm['curve'].mean().round(3))
    maxFm_r = str(fm['curve'].max().round(3))
    fnr_r = str(fnr.round(3))
    mean_dice = str(dice_total / total_len)
    mean_iou = str(iou_total / total_len)
    print("totallen:{}".format(total_len))
    print("dice_total:{}".format(dice_total))
    print("iou_total:{}".format(iou_total))

    eval_record = str(
        'Model:' + model_r + ',' +
        'Dataset:' + dataset + '||' +
        'Smeasure:' + Smeasure_r + '; ' +
        'wFmeasure:' + Wmeasure_r + '; ' +
        'MAE:' + MAE_r + '; ' +
        'fnr:' + fnr_r + ';' +
        'adpEm:' + adpEm_r + '; ' +
        'meanEm:' + meanEm_r + '; ' +
        'maxEm:' + maxEm_r + '; ' +
        'adpFm:' + adpFm_r + '; ' +
        'meanFm:' + meanFm_r + '; ' +
        'maxFm:' + maxFm_r + '; ' +
        'mean_dice:' + mean_dice + '; ' +
        'mean_iou:' + mean_iou
    )

    print(eval_record)
    print('#' * 50)
    # 定义路径
    output_dir = "output"
    file_path = os.path.join(output_dir, "eval_record.txt")

    # 1. 创建目录（如果不存在）
    # os.makedirs(output_dir, exist_ok=True)  # 这只会创建output目录

    # 2. 创建文件
    with open(file_path, 'w') as f:  # 'w'模式会自动创建不存在的文件
        f.write(eval_record)
        f.write("\n")  # 写入空内容，或初始化内容


def dice_coefficient(pred, target, threshold, smooth=1e-6):
    """
    计算灰度图像的 Dice 系数 (NumPy 实现)
    Args:
        pred: numpy.ndarray (H,W) 或 (B,H,W), 灰度图 (0-255)
        target: numpy.ndarray (H,W) 或 (B,H,W), 灰度图 (0-255)
        threshold: 二值化阈值 (0-255)
        smooth: 平滑系数防止除零
    Returns:
        dice: 标量 (单张) 或 numpy.ndarray (批量)
    """
    pred_bin = (pred >= threshold).astype(np.float32)
    target_bin = target.astype(np.float32)

    intersection = np.sum(pred_bin * target_bin)
    union = np.sum(pred_bin) + np.sum(target_bin)
    return (2.0 * intersection) / (union + smooth)


def iou(pred, target, threshold, smooth=1e-6):
    """
    计算灰度图像的 IoU (NumPy 实现)
    Args:
        pred: numpy.ndarray (H,W) 或 (B,H,W), 灰度图 (0-255)
        target: numpy.ndarray (H,W) 或 (B,H,W), 灰度图 (0-255)
        threshold: 二值化阈值 (0-255)
        smooth: 平滑系数防止除零
    Returns:
        iou: 标量 (单张) 或 numpy.ndarray (批量)
    """
    pred_bin = (pred >= threshold).astype(np.float32)
    target_bin = target.astype(np.float32)

    intersection = np.sum(pred_bin * target_bin)
    union = np.sum(pred_bin) + np.sum(target_bin) - intersection
    return intersection / (union + smooth)

def evaluate_dice_iou(pred, target):
    """计算整个数据集的 mDice 和 mIoU（输入为二值图像列表）"""
    if pred.max() > 1.0:
        pred = pred / 255.0
    if target.max() > 1.0:
        target = (target > 128).astype(np.float32)

    thresholds = np.linspace(0.0, 1.0, 256)  # 0~1 的 256 个阈值
    max_dice, max_iou = 0.0, 0.0
    best_threshold_dice, best_threshold_iou = 0.0, 0.0
    for t in thresholds:
        current_dice = dice_coefficient(pred, target, t)
        current_iou = iou(pred, target, t)

        if current_dice > max_dice:
            max_dice = current_dice
            best_threshold_dice = t
        if current_iou > max_iou:
            max_iou = current_iou
            best_threshold_iou = t
    print("best_threshold_dice:{}".format(best_threshold_dice))
    print("best_threshold_iou:{}".format(best_threshold_iou))
    print("max_dice:{}".format(max_dice))
    print("max_iou:{}".format(max_iou))
    return max_dice, max_iou

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default='Vcamba')
    parser.add_argument("--pred_root", default='')
    parser.add_argument("--GT_root", default='')
    parser.add_argument("--record_path", default=None)


    args = parser.parse_args()
    datasets = ['MoCA-Mask']
    existed_pred = os.listdir(args.pred_root)
    for dataset in datasets:
        if dataset in existed_pred:
            eval(parser, dataset)