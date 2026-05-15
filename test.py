import os
import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common.meter import Meter
from common.utils import by, compute_accuracy, load_model, num_workers, setup_run
from common.episode_forward import msfin_episode_forward
from common.dataloader.samplers import CategoriesSampler
from common.dataloader.data_utils import dataset_builder
from models.msfin import MSFIN


def evaluate(epoch, model, loader, args=None, set='val'):
    model.eval()

    loss_meter = Meter()
    acc_meter = Meter()

    label = torch.arange(args.way, dtype=torch.long, device='cuda').repeat(args.query)

    tqdm_gen = tqdm.tqdm(loader)

    with torch.no_grad():
        for i, (data, train_labels) in enumerate(tqdm_gen, 1):
            data = data.cuda()
            logits = msfin_episode_forward(model, data, args)
            loss = F.cross_entropy(logits, label)
            acc = compute_accuracy(logits, label)

            loss_meter.update(loss.item())
            acc_meter.update(acc)
            tqdm_gen.set_description(
                f'[{set:^5}] epo:{epoch!s:>3} | avg.loss:{loss_meter.avg():.4f} | avg.acc:{by(acc_meter.avg())} (curr:{acc:.3f})'
            )

    return loss_meter.avg(), acc_meter.avg(), acc_meter.confidence_interval()


def test_main(model, args):
    model = load_model(model, os.path.join(args.save_path, 'max_acc.pth'))

    Dataset = dataset_builder(args)
    test_set = Dataset('test', args)
    nw = num_workers()
    sampler = CategoriesSampler(test_set.label, args.test_episode, args.way, args.shot + args.query)
    test_loader = DataLoader(test_set, batch_sampler=sampler, num_workers=nw, pin_memory=True)

    _, test_acc, test_ci = evaluate('best', model, test_loader, args, set='test')
    print(f'[final] epo:{"best":>3} | {by(test_acc)} +- {test_ci:.3f}')

    return test_acc, test_ci


if __name__ == '__main__':
    args = setup_run(arg_mode='test')
    dataset_builder(args)
    model = MSFIN(args).cuda()
    model = nn.DataParallel(model, device_ids=args.device_ids)
    test_main(model, args)
