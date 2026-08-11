import os
import re
import argparse
import numpy as np
import torch

from dataset_model import get_dataset, get_augmentation, get_network, MLP
from utils import evaluation


parser = argparse.ArgumentParser()

parser.add_argument('--dataset_name', default='SPD_real', type=str)
parser.add_argument('--dataset_path', default='../data/SPD_real/', type=str)
parser.add_argument('--test_split', default='test', type=str)
parser.add_argument('--test_independent', default=1, type=int)

parser.add_argument('--network', default='res18', type=str)
parser.add_argument('--classifier_type', default='Linear', type=str)
parser.add_argument('--classifier_dim', default='512,512,11', type=str)

parser.add_argument('--checkpoint_path', default=None, type=str)
parser.add_argument('--checkpoint_dir', default=None, type=str)

parser.add_argument('--batchsize_evaluation', default=128, type=int)
parser.add_argument('--num_workers', default=0, type=int)
parser.add_argument('--num_generate_photon', default=5, type=int)

args = parser.parse_args()


def build_classifier(args):
    indim_classifier, hiddim_classifier, outdim_classifier = args.classifier_dim.split(',')
    indim_classifier = int(indim_classifier)
    hiddim_classifier = [int(hiddim_classifier)]
    outdim_classifier = int(outdim_classifier)

    if args.classifier_type == 'MLP':
        classifier = MLP(indim_classifier, hiddim_classifier, outdim_classifier)
    elif args.classifier_type == 'Linear':
        classifier = torch.nn.Linear(indim_classifier, outdim_classifier)
    else:
        raise NotImplementedError

    return classifier


def get_labeled_number_from_ckpt(path):
    name = os.path.basename(path)
    match = re.search(r'checkpoint_(\d+)_\.pth\.tar', name)
    if match is None:
        return -1
    return int(match.group(1))


def eval_one_checkpoint(ckpt_path, test_loader, args):
    print(f"\nLoading checkpoint: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location='cpu')

    model = get_network(args)
    model.fc = torch.nn.Identity()

    classifier = build_classifier(args)

    model.load_state_dict(checkpoint['model_state_dict'])
    classifier.load_state_dict(checkpoint['classifier_state_dict'])

    model.cuda()
    classifier.cuda()

    model.eval()
    classifier.eval()

    acc = evaluation(test_loader, classifier, model=model)

    labeled_num = get_labeled_number_from_ckpt(ckpt_path)

    print(f"checkpoint: {os.path.basename(ckpt_path)}")
    print(f"labeled samples: {labeled_num}")
    print(f"test split: {args.test_split}")
    print(f"acc: {acc:.6f}")

    return labeled_num, acc


def main():
    transform_test = get_augmentation(args, train=False)

    testset = get_dataset(
        args,
        transform_test,
        index=None,
        train=False,
        random_single=2
    )

    test_loader = torch.utils.data.DataLoader(
        testset,
        batch_size=args.batchsize_evaluation,
        num_workers=args.num_workers,
        shuffle=False,
        drop_last=False
    )

    print("test set length:", len(testset))
    print("test split:", args.test_split)

    results = []

    if args.checkpoint_path is not None:
        labeled_num, acc = eval_one_checkpoint(args.checkpoint_path, test_loader, args)
        results.append((labeled_num, acc))

    elif args.checkpoint_dir is not None:
        ckpt_files = [
            os.path.join(args.checkpoint_dir, f)
            for f in os.listdir(args.checkpoint_dir)
            if f.startswith('checkpoint_') and f.endswith('_.pth.tar')
        ]

        ckpt_files = sorted(ckpt_files, key=get_labeled_number_from_ckpt)

        for ckpt_path in ckpt_files:
            labeled_num, acc = eval_one_checkpoint(ckpt_path, test_loader, args)
            results.append((labeled_num, acc))

    else:
        raise ValueError("Please provide --checkpoint_path or --checkpoint_dir")

    results = np.array(results, dtype=float)

    if args.checkpoint_dir is not None:
        save_path = os.path.join(
            args.checkpoint_dir,
            f"eval_{args.test_split}_acc.npy"
        )
    else:
        save_path = f"eval_{args.test_split}_acc.npy"

    np.save(save_path, results)

    print("\nFinal results:")
    for labeled_num, acc in results:
        print(f"{int(labeled_num)} labeled samples: {acc:.6f}")

    print(f"\nSaved to: {save_path}")


if __name__ == '__main__':
    main()
