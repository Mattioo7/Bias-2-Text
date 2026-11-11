import argparse
import os
import shutil
import time
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.optim
import torch.utils.data
import numpy as np
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from resnet import get_model
from data_loader import prepare_data
from arguments import get_arguments, B2T_DEBIAS_DIR

torch.multiprocessing.set_sharing_strategy('file_system')

# Everything heavier than parsing arguments lives in main(): on Windows, DataLoader workers
# re-import this module, and module-level setup would rebuild the model in every worker.
args = get_arguments()
use_cuda = True
device = torch.device("cuda" if use_cuda else "cpu")


def build_model():
    model = get_model(args)

    if torch.cuda.is_available():
        model.cuda()
        torch.backends.cudnn.benchmark = True
    if args.amp:
        # NHWC layout is what Tensor Core convolutions run fastest on; the math is unchanged.
        model = model.to(memory_format=torch.channels_last)

    return model


def autocast():
    """bfloat16 autocast when --amp is set. bf16 has float32's exponent range, so gradients
    cannot underflow and no GradScaler is needed; weights and optimizer steps stay float32."""
    return torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=args.amp)


def to_device(batch):
    """Move a batch to the GPU without blocking (needs pin_memory in the DataLoader)."""
    memory_format = torch.channels_last if args.amp else torch.contiguous_format
    inputs = batch['x'].to(device, non_blocking=True, memory_format=memory_format)
    targets = batch['y'].to(device, non_blocking=True)
    biases = batch['a'].to(device, non_blocking=True)
    return inputs, targets, biases


def accuracy(output, target, topk=(1,)):
    """Computes the precision@k for the specified values of k"""
    maxk = max(topk)
    batch_size = target.size(0)

    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))

    res = []
    for k in topk:
        correct_k = correct[:k].view(-1).float().sum(0)
        res.append(correct_k.mul_(100.0 / batch_size))
    return res


class GroupEMA:
    def __init__(self, size, step_size=0.01):
        self.step_size = step_size
        self.group_weights = torch.ones(size).cuda() / size

    def update(self, group_loss, group_count):
        self.group_weights = self.group_weights * torch.exp(self.step_size * group_loss.data)
        self.group_weights = self.group_weights / self.group_weights.sum()
        
        weighted_loss = group_loss @ self.group_weights
        return weighted_loss


def test(model, test_loader, writer, epoch, log='valid'):
    model.eval()
    
    ys = []
    bs = []
    test_losses = []
    corrects = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(test_loader, desc=f'  eval {log}', leave=False, dynamic_ncols=True)):
            inputs, targets, _ = to_device(batch)
            with autocast():
                y_hat = model(inputs)
            y_hat = y_hat.float()
            test_loss = F.cross_entropy(y_hat, targets, reduction='none')
            _, predicted = y_hat.cpu().max(1)
            correct = predicted.eq(batch['y'])
            
            test_losses.append(test_loss.cpu())
            corrects.append(correct)
            ys.append(batch['y'])
            bs.append(batch['a'])
            
    test_losses = torch.cat(test_losses)
    corrects = torch.cat(corrects)
    ys = torch.cat(ys)
    bs = torch.cat(bs)
    
    num_groups = 4
    group = ys*2 + bs
    group_indices = dict()
    for i in range(num_groups):
        group_indices[i] = np.where(group == i)[0]
    
    worst_accuracy = 100
    group_accs = []
    for i in range(num_groups):
        correct = corrects[group_indices[i]].sum().item()
        accuracy = 100. * correct / len(group_indices[i])
        group_accs.append(accuracy)
        worst_accuracy = min(worst_accuracy, accuracy)
        writer.add_scalar(f'{log}/accuracy_group{i}', accuracy, epoch)

    writer.add_scalar(f'{log}/accuracy_worst_group', worst_accuracy, epoch)

    accuracy = 100. * corrects.sum().item() / len(test_loader.dataset)
    writer.add_scalar(f'{log}/accuracy_average', accuracy, epoch)

    return worst_accuracy, accuracy, group_accs


def train(train_loader, model, optimizer, group_weight_ema, epoch):
    train_loss = 0
    criterion = nn.CrossEntropyLoss(reduction='none')
    num_groups = 4

    pbar = tqdm(train_loader, desc=f'  train ep {epoch+1}', leave=False, dynamic_ncols=True)
    for batch_idx, batch in enumerate(pbar):
        model.train()
        inputs, targets, biases = to_device(batch)

        with autocast():
            y_hat = model(inputs)
        # Loss and group-weight math run in float32 outside autocast.
        y_hat = y_hat.float()
        cost_y = criterion(y_hat, targets)
        prec_train = accuracy(y_hat.data, targets.data, topk=(1,))[0]

        group_idx = targets*2 + biases
        group_map = (group_idx == torch.arange(num_groups).unsqueeze(1).long().cuda()).float()
        group_count = group_map.sum(1)
        group_denom = group_count + (group_count == 0).float()  # avoid nans
        group_loss = (group_map @ cost_y.view(-1)) / group_denom
        
        weighted_loss = group_weight_ema.update(group_loss, group_count)
        loss = weighted_loss
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        train_loss += cost_y.mean().item()
        pbar.set_postfix(loss=f'{train_loss / (batch_idx + 1):.4f}', acc=f'{float(prec_train):.2f}')

    return train_loss/(batch_idx+1)


def print_args(args):
    params = vars(args)
    width = max(len(k) for k in params)
    print('Parameters:')
    for key, value in params.items():
        if isinstance(value, str) and os.path.isabs(value):
            value = os.path.normpath(value)
        print(f'  {key:<{width}} : {value}')
    print('', flush=True)


def main():
    print_args(args)
    torch.manual_seed(args.seed)

    print(f'[1/5] Loading {args.dataset} data from {args.data_root} (pseudo bias: {args.pseudo_bias})...', flush=True)
    train_loader, _, valid_loader, test_loader = prepare_data(args)
    print(f'      train: {len(train_loader.dataset)} images, {len(train_loader)} batches; '
          f'valid: {len(valid_loader.dataset)}; test: {len(test_loader.dataset)}', flush=True)

    print(f'[2/5] Building model on {device}...', flush=True)
    model = build_model()

    if args.optimizer == 'sgd':
        optimizer = torch.optim.SGD(model.parameters(), args.lr,
                                    momentum=args.momentum, weight_decay=args.weight_decay)
    elif args.optimizer == 'adam':
        optimizer = torch.optim.Adam(model.parameters(), args.lr)
    else:
        raise NotImplementedError

    num_groups = 4
    group_weight_ema = GroupEMA(size=num_groups, step_size=0.01)

    log_dir = os.path.join(B2T_DEBIAS_DIR, 'results', args.dataset, args.name)
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    writer = SummaryWriter(log_dir)
    print(f'[3/5] Logging to {log_dir} (optimizer: {args.optimizer}, lr: {args.lr})', flush=True)

    print(f'[4/5] Training for {args.epochs} epochs...', flush=True)
    best_val_acc, best_val_avg_acc = 0, 0
    best_test_acc, best_test_avg_acc = 0, 0
    best_epoch = 0
    epoch_bar = tqdm(range(args.epochs), desc='Epochs', dynamic_ncols=True)
    for epoch in epoch_bar:
        train_loss = train(train_loader, model, optimizer, group_weight_ema, epoch)
        writer.add_scalar(f'train/train_loss', train_loss, epoch)

        valid_acc, valid_avg_acc, val_groups = test(model, valid_loader, writer, epoch, 'valid')

        # The reported test numbers come only from epochs with a new best valid score, so the test
        # set is evaluated there, plus every --test_freq epochs to keep a sparse curve in TensorBoard.
        new_best = valid_acc >= best_val_acc
        periodic = args.test_freq > 0 and (epoch + 1) % args.test_freq == 0
        if new_best or periodic:
            test_acc, test_avg_acc, test_groups = test(model, test_loader, writer, epoch, 'test')
            test_log = (f'| test wg {test_acc:.2f} avg {test_avg_acc:.2f} '
                        f'| test g: {"/".join(f"{a:.1f}" for a in test_groups)}')
        else:
            test_log = '| test skipped'

        saved = ''
        if new_best:
            best_val_acc, best_val_avg_acc = valid_acc, valid_avg_acc
            best_test_acc, best_test_avg_acc = test_acc, test_avg_acc
            best_epoch = epoch
            state_dict = {'model': model.state_dict(), 'group_weights': group_weight_ema.group_weights,
                          'epoch': epoch + 1, 'val_worst_acc': valid_acc}
            ckpt_path = os.path.join(log_dir, 'best.pth')
            torch.save(state_dict, ckpt_path)
            saved = '  * saved'

        tqdm.write(f'ep {epoch+1:3d} | loss {train_loss:.4f} '
                   f'| val wg {valid_acc:.2f} avg {valid_avg_acc:.2f} '
                   f'| val g: {"/".join(f"{a:.1f}" for a in val_groups)} '
                   f'{test_log}{saved}')
        epoch_bar.set_postfix(best_wg=f'{best_val_acc:.2f}@{best_epoch+1}')

        if args.patience > 0 and epoch - best_epoch >= args.patience:
            tqdm.write(f'Early stopping at epoch {epoch+1}: no new best valid worst-group accuracy '
                       f'for {args.patience} epochs (best at epoch {best_epoch+1}).')
            break

    print('[5/5] Summary', flush=True)
    print(f'Best worst group accuracy (val) at epoch {best_epoch + 1}: {best_val_acc}')
    print(f'Best average accuracy (val) at epoch {best_epoch + 1}: {best_val_avg_acc}')
    print(f'Best worst group accuracy (test) at epoch {best_epoch + 1}: {best_test_acc}')
    print(f'Best average accuracy (test) at epoch {best_epoch + 1}: {best_test_avg_acc}')
    print('Done.', flush=True)


if __name__ == '__main__':
    main()
