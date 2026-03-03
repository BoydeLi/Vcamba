import sys
import os

import imageio

sys.path.append('models')
sys.path.append('dataloaders')
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import torch
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
import numpy as np
import logging
import glob
import time
import cv2
from datetime import datetime
from dataloaders import video_dataloader_long
from utils import utils
from utils.utils import adjust_lr
from tensorboardX import SummaryWriter
from eval.metrics import Smeasure
from skimage import img_as_ubyte
from config import get_config
from models.vcamba import VideoModel as Network
import random
from utils.Hybrid_Eloss import hybrid_e_loss
from thop import profile
# from utils import pt_utils

def structure_loss(pred, mask):
    """
    loss function (ref: F3Net-AAAI-2020)
    """
    weit = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduce='mean')
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))

    pred = torch.sigmoid(pred)
    inter = ((pred * mask) * weit).sum(dim=(2, 3))
    union = ((pred + mask) * weit).sum(dim=(2, 3))
    wiou = 1 - (inter + 1) / (union - inter + 1)
    return (wbce + wiou).mean()


def train(train_loader, model, optimizer, epoch, save_path, writer):
    """
    train function
    """
    global step
    loss_record = utils.AvgrageMeter()
    model.train()
    # if freeze_status:
    #     pt_utils.frozen_bn_stats(model.encoder, freeze_affine=freeze_affine)
    epoch_step = 0
    try:
        for i, data_blob in enumerate(train_loader, start=1):
            optimizer.zero_grad()

            images = data_blob[0].cuda()
            gts = data_blob[1].cuda()

            n = images.size(0)

            inputs = images

            preds = model(inputs)

            gts_sup = gts.view(-1, *(gts.shape[2:]))

            loss = hybrid_e_loss(preds[0], gts_sup) + hybrid_e_loss(preds[1], gts_sup) + hybrid_e_loss(preds[2], gts_sup) + hybrid_e_loss(preds[3], gts_sup)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), opt.clip)
            optimizer.step()

            step += 1
            epoch_step += 1
            loss_record.update(loss.item(), n)

            if i % 5 == 0:
                writer.add_scalar('loss', loss, global_step=step)

            if i % opt.report_freq == 0:  ##多少个batch后展示loss
                logging.info('epoch: %d train step: %03d loss: %e', epoch, i, loss_record.avg)

        writer.add_scalar('Loss-epoch', loss_record.avg, global_step=epoch)
        return loss_record.avg

    except KeyboardInterrupt:
        print('Keyboard Interrupt: save model and exit.')
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        torch.save(model.state_dict(), save_path + '/Net_epoch_{}.pth'.format(epoch + 1))
        print('Save checkpoints successfully!')
        raise


def val(test_loader, model, dataset):
    """
    validation function
    """
    global best_mae, best_epoch
    model.eval()
    SM = Smeasure()

    img_val_num = 0
    with torch.no_grad():
        mae_sum = 0
        for i in range(test_loader.size):
            images, gts, names, scene, gt_name = test_loader.load_data()

            images = images.cuda()
            inputs = images
            ###########################
            preds = model(inputs)
            ###########################

            preds12 = preds[3]

            gts = gts.squeeze(0)
            # gts = np.asarray(gts, np.float32)
            for res, gt, name in zip(preds12[:], gts[:], names[:]): ##preds和gts有多帧，因此逐个迭代
                if dataset == "MoCA":
                    if name[-5] in ['0', '5']:
                        res = res.unsqueeze(0)
                        gt = gt.unsqueeze(0)
                        res = F.interpolate(res, size=gt.shape[2:], mode='bilinear', align_corners=False)
                        res = res.sigmoid().data.cpu().numpy().squeeze()
                        gt = gt.data.cpu().numpy().squeeze()
                        gt = np.asarray(gt, np.float32)
                        gt /= (gt.max() + 1e-8)

                        SM.step_by_train(pred=img_as_ubyte(res), gt_name=name, set_name='MoCA', scene=scene)

                        res = (res - res.min()) / (res.max() - res.min() + 1e-8)
                        mae_sum += np.sum(np.abs(res - gt)) * 1.0 / (gt.shape[0] * gt.shape[1])
                        img_val_num += 1
                else:
                    cad_name = name.split('.')[0].split('_')[1]
                    if cad_name == gt_name:
                        res = res.unsqueeze(0)
                        gt = gt.unsqueeze(0)
                        res = F.interpolate(res, size=gt.shape[2:], mode='bilinear', align_corners=False)
                        res = res.sigmoid().data.cpu().numpy().squeeze()
                        gt = gt.data.cpu().numpy().squeeze()
                        gt = np.asarray(gt, np.float32)
                        gt /= (gt.max() + 1e-8)

                        SM.step_by_train(pred=img_as_ubyte(res), gt_name=name, set_name='MoCA', scene=scene)

                        res = (res - res.min()) / (res.max() - res.min() + 1e-8)

                        mae_sum += np.sum(np.abs(res - gt)) * 1.0 / (gt.shape[0] * gt.shape[1])
                        img_val_num += 1


        mae = mae_sum / img_val_num
        sm = SM.get_results()['sm']
    return mae, sm

def pred(test_loader, model, results_path, dataset):
    """
    validation function
    """
    global best_mae, best_epoch
    model.eval()
    SM = Smeasure()
    inferTimeSum = 0

    img_val_num = 0
    with torch.no_grad():
        mae_sum = 0
        for i in range(test_loader.size):
            images, gts, names, scene, gt_name = test_loader.load_data()

            images = images.cuda()
            inputs = images
            ###########################
            start_time = time.time()
            preds = model(inputs)
            inferTime = (time.time() - start_time)
            inferTimeSum += inferTime
            ###########################

            preds12 = preds[3]
            new_esults_path = results_path + '/' + scene
            if not os.path.exists(new_esults_path):
                os.makedirs(new_esults_path)

            gts = gts.squeeze(0)
            for res, gt, name in zip(preds12[:], gts[:], names[:]): ##preds和gts有多帧，因此逐个迭代

                if dataset == "MoCA":
                    if name[-5] in ['0', '5']:
                        res = res.unsqueeze(0)
                        gt = gt.unsqueeze(0)
                        res = F.interpolate(res, size=gt.shape[2:], mode='bilinear', align_corners=False)
                        res = res.sigmoid().data.cpu().numpy().squeeze()
                        gt = gt.data.cpu().numpy().squeeze()
                        gt = np.asarray(gt, np.float32)
                        gt /= (gt.max() + 1e-8)

                        SM.step_by_train(pred=img_as_ubyte(res), gt_name=name, set_name='MoCA', scene=scene)


                        res = (res - res.min()) / (res.max() - res.min() + 1e-8)
                        name = name.replace(".jpg", ".png")
                        imageio.imwrite(new_esults_path + '/' + name, img_as_ubyte(res))
                        mae_sum += np.sum(np.abs(res - gt)) * 1.0 / (gt.shape[0] * gt.shape[1])
                        img_val_num += 1
                else:
                    cad_name = name.split('.')[0].split('_')[1]

                    if cad_name == gt_name:
                        res = res.unsqueeze(0)
                        gt = gt.unsqueeze(0)
                        res = F.interpolate(res, size=gt.shape[2:], mode='bilinear', align_corners=False)
                        res = res.sigmoid().data.cpu().numpy().squeeze()
                        gt = gt.data.cpu().numpy().squeeze()
                        gt = np.asarray(gt, np.float32)
                        gt /= (gt.max() + 1e-8)
                        cad_name = cad_name + "_gt.png"
                        SM.step_by_train(pred=img_as_ubyte(res), gt_name=cad_name, set_name='CAD2016', scene=scene)

                        res = (res - res.min()) / (res.max() - res.min() + 1e-8)

                        imageio.imwrite(new_esults_path + '/' + cad_name, img_as_ubyte(res))
                        mae_sum += np.sum(np.abs(res - gt)) * 1.0 / (gt.shape[0] * gt.shape[1])
                        img_val_num += 1


        mae = mae_sum / img_val_num
        sm = SM.get_results()['sm']
        avgInferTime = inferTimeSum / test_loader.size
        totalInferTime = inferTimeSum
    return mae, sm, avgInferTime, totalInferTime

def create_log():
  utils.create_exp_dir(opt.save_path, scripts_to_save=glob.glob('*.py'))
  utils.save_scripts(opt.save_path, scripts_to_save=glob.glob('./models/*.py'))

  log_format = '%(asctime)s %(message)s'  ##配置日志文件
  logging.basicConfig(stream=sys.stdout, level=logging.INFO,
                      format=log_format, datefmt='%m/%d %I:%M:%S %p')
  fh = logging.FileHandler(os.path.join(opt.save_path, 'log.txt'))
  fh.setFormatter(logging.Formatter(log_format))
  logging.getLogger().addHandler(fh)

  return logging

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--epoch', type=int, default=200, help='epoch number')
    parser.add_argument('--window_length', type=int, default=5, help='frame number')
    parser.add_argument('--lr', type=float, default=1e-6, help='learning rate')
    parser.add_argument('--batchsize', type=int, default=2, help='training batch size')
    parser.add_argument('--trainsize', type=int, default=384, help='training dataset size')
    parser.add_argument('--clip', type=float, default=0.1, help='gradient clipping margin')
    parser.add_argument('--beta', type=float, default=0.0005, help='weighting on KL')
    parser.add_argument('--decay_rate', type=float, default=0.1, help='decay rate of learning rate')
    parser.add_argument('--decay_period', type=int, default=50, help='every n epochs decay learning rate')
    parser.add_argument('--dataset', type=str, default='MoCA')
    parser.add_argument('--step_size', type=int, default=1, help='step of fft frequency bands decomposition')
    parser.add_argument('--report_freq', type=int, default=100, help='loss show batch')

    parser.add_argument('--resume', type=str, default=None, help='train from checkpoints')
    parser.add_argument('--cuda', type=int, default=1, help='use cuda? Default=True')
    parser.add_argument('--gpu_id', type=str, default='1', help='train use gpu')
    parser.add_argument('--seed', type=int, default=8, help='random seed to use. Default=123')
    parser.add_argument('--save_path', type=str,default='./train', help='the path to save model and log')
    parser.add_argument('--results_path', type=str, default='./train/results', help='the path to save model and log')
    parser.add_argument('--model_name', type=str, default='Base', help='name of the network')
    parser.add_argument('--parallel', type=str, default=False, help='name of the network')
    # //////////////////////////////////////////////////////////////////////////////////////
    parser.add_argument('--pretrained_cod10k', default="./pretrain/weights/Net_epoch_best_95_1.pth", help='path to the pretrained Swin Transformer')
    parser.add_argument('--cfg', type=str, metavar="FILE", default="./configs/vmambav2_base_224.yaml", help='path to config file', )
    parser.add_argument('--pretrained', type=str, default="./models/checkpoints/vssm_base_0229_ckpt_epoch_237.pth", help='pretrained weight from checkpoint, could be imagenet22k pretrained weight')
    parser.add_argument(
        "--opts",
        help="Modify config options by adding 'KEY VALUE' pairs. ",
        default=None,
        nargs='+',
    )
    # //////////////////////////////////////////////////////////////////////////////////////

    opt = parser.parse_args()
    config = get_config(opt)

    opt.save_path = 'train/{}-'.format(time.strftime("%Y%m%d-%H%M%S"))  # 保存当前目录下所有python文件
    logging = create_log()

    cuda = opt.cuda
    if cuda and not torch.cuda.is_available():
        raise Exception("No GPU found, please run without --cuda")

    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.enabled = True
    set_seed(opt.seed)
    # os.environ["CUDA_VISIBLE_DEVICES"] = opt.gpu_id
    # build the model
    model = Network(config, is_pretrain=True)
    if opt.parallel:
        model = model.cuda()
        model = torch.nn.DataParallel(model, device_ids=[0, 1])
    else:
        model = model.cuda()

    logging.info("param size = %fMB", utils.count_parameters_in_MB(model))
    # if opt.resume is not None:
    #     model.load_state_dict(torch.load(opt.resume), strict=True)
    #     print('Loading model from ', opt.resume)

    optimizer = torch.optim.Adam(model.parameters(), opt.lr)
    # optimizer = AdamW(model.parameters(), opt.lr, weight_decay=1e-6)

    # load data
    print('===> Loading datasets')

    train_loader, val_loader = video_dataloader_long(opt)
    total_step = len(train_loader)

    print('total steps:{}'.format(total_step))
    # logging
    logging.info("Network-Train")
    logging.info('Config: epoch: {}; lr: {}; batchsize: {}; trainsize: {}; clip: {}; decay_rate: {}; load: {}; '
                 'save_path: {}; decay_epoch: {}'.format(opt.epoch, opt.lr, opt.batchsize, opt.trainsize, opt.clip,
                                                         opt.decay_rate, opt.resume, opt.save_path, opt.decay_period))
    step = 0
    writer = SummaryWriter(opt.save_path)

    global best_mae, best_epoch, best_sm, best_sm_epoch
    reload_model = False
    Test = False

    if(Test):
        start_epo = 5
        model_date = ''
        # para = torch.load('./train/' + model_date + '/Net_epoch_best_' + str(start_epo) + '.pth')
        para = torch.load('./train/' + model_date + '/Net_epoch_best_sm.pth')
        model.load_state_dict(para)
        if opt.dataset == "MoCA":
            model_date = model_date + '/MoCA-Mask'
        else:
            model_date = model_date + '/CAD2016'
        for epoch in range(start_epo + 1, opt.epoch):
            val_start_time = time.time()
            results_path = opt.results_path + '/' + model_date
            valid_mae, valid_sm, avgInferTime, totalInferTime = pred(val_loader, model, results_path, opt.dataset)
            val_toal_time = time.time() - val_start_time
            avgFPS = 1 / avgInferTime
            logging.info('test epoch %f valid_mae %f valid_sm %f', epoch, valid_mae, valid_sm)
            print('test Vcamba avgInferTime %f avgFPS %f totalInferTime %f val_toal_time %f', avgInferTime, avgFPS, totalInferTime, val_toal_time)
    else:
        if (reload_model):
            start_epo = 99
            para = torch.load('./Net_epoch_best' + str(start_epo) + '.pth')
            model.load_state_dict(para)
            best_sm = 0
            best_mae = 1
            best_epoch = 0
            best_sm_epoch = 0
            for epoch in range(start_epo + 1, opt.epoch):
                cur_lr = adjust_lr(optimizer, opt.lr, epoch, opt.decay_rate, opt.decay_period)  # 随着epoch增大，lr逐渐减小
                logging.info('epoch %d lr %e', epoch, cur_lr)
                writer.add_scalar('learning_rate', cur_lr, global_step=epoch)
                train_loss = train(train_loader, model, optimizer, epoch, opt.save_path, writer)
                logging.info('train epoch %d train_loss %f', epoch, train_loss)
                valid_mae, valid_sm = val(val_loader, model, opt.dataset)
                logging.info('test epoch %f valid_mae %f valid_sm %f', epoch, valid_mae, valid_sm)
                if epoch == 0:
                    best_sm = valid_sm
                    best_mae = valid_mae
                    best_epoch = epoch
                    best_sm_epoch = epoch
                else:
                    if valid_mae < best_mae:
                        best_mae = valid_mae
                        best_epoch = epoch
                        torch.save(model.state_dict(), opt.save_path + '/Net_epoch_best_mae.pth')
                    if valid_sm > best_sm:
                        best_sm = valid_sm
                        best_sm_epoch = epoch
                        torch.save(model.state_dict(), opt.save_path + '/Net_epoch_best_sm.pth')
                logging.info('[eval Info]:Epoch:{} MAE:{} sm:{} bestEpoch:{} bestMAE:{} best_sm_epoch:{} bestsm:{}'.format(epoch, valid_mae, valid_sm, best_epoch, best_mae, best_sm_epoch, best_sm))
        else:
            for epoch in range(opt.epoch):
                cur_lr = adjust_lr(optimizer, opt.lr, epoch, opt.decay_rate, opt.decay_period)  # 随着epoch增大，lr逐渐减小
                logging.info('epoch %d lr %e', epoch, cur_lr)
                writer.add_scalar('learning_rate', cur_lr, global_step=epoch)
                train_loss = train(train_loader, model, optimizer, epoch, opt.save_path, writer)
                logging.info('train epoch %d train_loss %f', epoch, train_loss)
                valid_mae, valid_sm = val(val_loader, model, opt.dataset)
                logging.info('test epoch %f valid_mae %f valid_sm %f', epoch, valid_mae, valid_sm)
                if epoch == 0:
                    best_sm = valid_sm
                    best_mae = valid_mae
                    best_epoch = epoch
                    best_sm_epoch = epoch
                else:
                    if valid_mae < best_mae:
                        best_mae = valid_mae
                        best_epoch = epoch
                        torch.save(model.state_dict(), opt.save_path + '/Net_epoch_best_mae.pth')
                    if valid_sm > best_sm:
                        best_sm = valid_sm
                        best_sm_epoch = epoch
                        torch.save(model.state_dict(), opt.save_path + '/Net_epoch_best_sm.pth')
                logging.info('[eval Info]:Epoch:{} MAE:{} sm:{} bestEpoch:{} bestMAE:{} best_sm_epoch:{} bestsm:{}'.format(epoch, valid_mae, valid_sm, best_epoch, best_mae, best_sm_epoch, best_sm))


