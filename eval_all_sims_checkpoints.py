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
parser.add_argument('--test_split', default='low', type=str)
parser.add_argument('--test_independent', default=1, type=int)
parser.add_argument('--ckpt_split', default='medium', type=str)
parser.add_argument('--res_root', default='../res', type=str)
parser.add_argument('--sampling_strategy', default='batch_inconsistency_learnability', type=str)
parser.add_argument('--training_mode', default=2, type=int)
parser.add_argument('--sim_list', default='1,2,3,4,5', type=str)
parser.add_argument('--exp_list', default='1,2,3', type=str)
parser.add_argument('--network', default='res18', type=str)
parser.add_argument('--classifier_type', default='Linear', type=str)
parser.add_argument('--classifier_dim', default='512,512,11', type=str)
parser.add_argument('--batchsize_evaluation', default=128, type=int)
parser.add_argument('--num_workers', default=0, type=int)
parser.add_argument('--save_dir', default='../res/eval_results', type=str)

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


def get_labeled_num_from_ckpt(path):
    name = os.path.basename(path)
    match = re.search(r'checkpoint_(\d+)_\.pth\.tar', name)
    if match is None:
        return -1
    return int(match.group(1))


def get_ckpt_files(ckpt_dir):
    if not os.path.exists(ckpt_dir):
        raise FileNotFoundError(f"Checkpoint dir not found: {ckpt_dir}")

    ckpt_files = [
        os.path.join(ckpt_dir, f)
        for f in os.listdir(ckpt_dir)
        if f.startswith('checkpoint_') and f.endswith('_.pth.tar')
    ]

    ckpt_files = sorted(ckpt_files, key=get_labeled_num_from_ckpt)

    if len(ckpt_files) == 0:
        raise FileNotFoundError(f"No checkpoint_*.pth.tar found in: {ckpt_dir}")

    return ckpt_files


def eval_one_checkpoint(ckpt_path, test_loader, args):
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

    del model
    del classifier
    torch.cuda.empty_cache()

    return acc


def build_test_loader(args, sim):
    args.num_generate_photon = sim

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

    print(f"Test split = {args.test_split}, sim = {sim}, test samples = {len(testset)}")

    return test_loader


def main():
    os.makedirs(args.save_dir, exist_ok=True)

    sim_list = [int(x) for x in args.sim_list.split(',')]
    exp_list = [int(x) for x in args.exp_list.split(',')]

    for sim in sim_list:
        print("\n############################################################")
        print(f"Start evaluating sim{sim}")
        print("############################################################")

        test_loader = build_test_loader(args, sim)

        all_exp_acc = []
        labeled_nums_ref = None

        for exp in exp_list:
            exp_name = (
                f"{args.dataset_name}_{args.sampling_strategy}"
                f"_exp{exp}_training_strategy{args.training_mode}"
            )

            ckpt_dir = os.path.join(
                args.res_root,
                f"sim{sim}",
                args.ckpt_split,
                args.dataset_name,
                exp_name
            )

            print("\n========================================")
            print(f"sim{sim}, exp{exp}")
            print(f"checkpoint dir: {ckpt_dir}")
            print("========================================")

            ckpt_files = get_ckpt_files(ckpt_dir)
            labeled_nums = [get_labeled_num_from_ckpt(p) for p in ckpt_files]

            if labeled_nums_ref is None:
                labeled_nums_ref = labeled_nums
            else:
                if labeled_nums != labeled_nums_ref:
                    raise ValueError(
                        f"Checkpoint rounds mismatch in sim{sim}, exp{exp}\n"
                        f"ref={labeled_nums_ref}\n"
                        f"cur={labeled_nums}"
                    )

            exp_acc = []

            for ckpt_path in ckpt_files:
                labeled_num = get_labeled_num_from_ckpt(ckpt_path)
                acc = eval_one_checkpoint(ckpt_path, test_loader, args)

                print(
                    f"sim{sim}, exp{exp}, "
                    f"checkpoint_{labeled_num}: acc={acc:.6f}"
                )

                exp_acc.append(acc)

            all_exp_acc.append(exp_acc)

        all_exp_acc = np.array(all_exp_acc)
        labeled_nums_ref = np.array(labeled_nums_ref)

        save_acc_path = os.path.join(
            args.save_dir,
            f"totacc_{args.sampling_strategy}_{args.test_split}_sim{sim}_ft.npy"
        )

        save_round_path = os.path.join(
            args.save_dir,
            f"rounds_{args.sampling_strategy}_{args.test_split}_sim{sim}.npy"
        )

        np.save(save_acc_path, all_exp_acc)
        np.save(save_round_path, labeled_nums_ref)

        print("\nSaved:")
        print(save_acc_path)
        print(save_round_path)
        print("acc shape:", all_exp_acc.shape)
        print("rounds:", labeled_nums_ref)


if __name__ == '__main__':
    main()
