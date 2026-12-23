import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # must be set before CUDA/cuBLAS initialises

from models import DrugBAN
from time import time
from utils import set_seed, seed_worker, graph_collate_func, mkdir
from configs import get_cfg_defaults
from dataloader import DTIDataset, MultiDataLoader
from torch.utils.data import DataLoader
from trainer import Trainer
import hatinh, equiban, equiban_v2, equiban_v3, equiban_v4, equiban_v5, equiban_v6, functools, glob, copy, math
from domain_adaptator import Discriminator
import torch
import argparse
import warnings
import pandas as pd

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

parser = argparse.ArgumentParser(description="DrugBAN for DTI prediction (pure PyTorch)")
parser.add_argument('--cfg', required=True, help="path to config file", type=str)
parser.add_argument('--data', required=True, type=str, metavar='TASK', help='dataset')
parser.add_argument('--split', default='random', type=str, metavar='S', help="split task",
                    choices=['random', 'cold', 'cluster', 'none'])
parser.add_argument('--seed', default=None, type=int, help="overrides SOLVER.SEED")
parser.add_argument('--wandb-mode', default=None, choices=['online', 'offline', 'disabled'],
                    help="overrides WANDB.MODE")
parser.add_argument('opts', nargs=argparse.REMAINDER,
                    help="extra config overrides, e.g. SOLVER.MAX_EPOCH 5 WANDB.PROJECT my_proj")
args = parser.parse_args()


def cfg_to_dict(cfg):
    return {k: cfg_to_dict(v) if isinstance(v, dict) else v for k, v in cfg.items()}


def main():
    torch.cuda.empty_cache()
    warnings.filterwarnings("ignore", message="invalid value encountered in divide")
    cfg = get_cfg_defaults()
    cfg.merge_from_file(args.cfg)
    cfg.merge_from_list(args.opts)
    if args.seed is not None:
        cfg.SOLVER.SEED = args.seed
    if args.wandb_mode is not None:
        cfg.WANDB.MODE = args.wandb_mode
    set_seed(cfg.SOLVER.SEED, cfg.SOLVER.DETERMINISTIC)

    suffix = str(int(time() * 1000))[6:]
    run_name = f"{cfg.METHOD}-{cfg.VERSION}_{args.data}_{args.split}_seed{cfg.SOLVER.SEED}_{suffix}"
    cfg.RESULT.OUTPUT_DIR = os.path.join(cfg.RESULT.OUTPUT_DIR, run_name)
    mkdir(cfg.RESULT.OUTPUT_DIR)
    with open(os.path.join(cfg.RESULT.OUTPUT_DIR, "config.yaml"), "w") as wf:
        wf.write(cfg.dump())
    print(f"Config yaml: {args.cfg}")
    print(f"Hyperparameters: {dict(cfg)}")
    print(f"Running on: {device}", end="\n\n")

    dataFolder = f'./datasets/{args.data}'
    if args.split != 'none':  # 'none' = csv files directly in the dataset folder (e.g. bindingdb_sample)
        dataFolder = os.path.join(dataFolder, str(args.split))
    max_nodes = cfg.DRUG.MAX_NODES

    pid_map, esm_table = None, None
    is_equi = cfg.METHOD in ('EquiBAN', 'EquiBAN_v2', 'EquiBAN_v3', 'EquiBAN_v4', 'EquiBAN_v5', 'EquiBAN_v6')
    is_v6 = cfg.METHOD == 'EquiBAN_v6'
    is_v5 = cfg.METHOD == 'EquiBAN_v5'
    is_v4 = cfg.METHOD == 'EquiBAN_v4'
    is_v3 = cfg.METHOD == 'EquiBAN_v3'
    is_v2 = cfg.METHOD == 'EquiBAN_v2' or is_v3 or is_v4 or is_v5 or is_v6      # v3-v6 reuse the v2 dataset / collate (did + pid in every batch)
    if is_equi or (cfg.METHOD == 'HaTinh' and cfg.HATINH.ESM):
        from esm_embed import build_esm_table
        seqs = sorted(set(pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(dataFolder, '*.csv'))])['Protein']))
        t0 = time()
        pid_map, esm_table = build_esm_table(seqs, device, model_name=cfg.EQUIBAN.ESM_MODEL if is_equi else cfg.HATINH.ESM_MODEL)
        print(f"ESM-2 table {tuple(esm_table.shape)} for {len(seqs)} proteins ready in {time() - t0:.0f}s")

    def make_ds(df, train=False):
        if is_v2:
            return equiban_v2.EquiV2DTIDataset(df.index.values, df, max_nodes, cfg.EQUIBAN.AUG_ATOM if train else 0.0, pid_map)
        if is_equi:
            return equiban.EquiDTIDataset(df.index.values, df, max_nodes, cfg.EQUIBAN.AUG_ATOM if train else 0.0, pid_map)
        if train:
            return DTIDataset(df.index.values, df, max_nodes, cfg.HATINH.TYPED_BONDS, cfg.HATINH.AUG_PROT, cfg.HATINH.AUG_ATOM, pid_map)
        return DTIDataset(df.index.values, df, max_nodes, cfg.HATINH.TYPED_BONDS, pid_map=pid_map)

    if not cfg.DA.TASK:
        df_train = pd.read_csv(os.path.join(dataFolder, 'train.csv'))
        df_val = pd.read_csv(os.path.join(dataFolder, "val.csv"))
        df_test = pd.read_csv(os.path.join(dataFolder, "test.csv"))
        df_tr = df_train
        train_dataset = make_ds(df_train, train=True)
        val_dataset = make_ds(df_val)
        test_dataset = make_ds(df_test)
    else:
        df_train_source = pd.read_csv(os.path.join(dataFolder, 'source_train.csv'))
        df_train_target = pd.read_csv(os.path.join(dataFolder, 'target_train.csv'))
        df_test_target = pd.read_csv(os.path.join(dataFolder, 'target_test.csv'))
        df_tr = df_train_source
        train_dataset = make_ds(df_train_source, train=True)
        train_target_dataset = make_ds(df_train_target)
        test_target_dataset = make_ds(df_test_target)

    experiment = None
    if cfg.WANDB.USE and cfg.WANDB.MODE != "disabled":
        from wandb_logger import WandbExperiment
        tags = list(cfg.WANDB.TAGS) + [cfg.METHOD, cfg.VERSION, args.data, args.split, "DA" if cfg.DA.USE else "noDA",
                                       f"seed{cfg.SOLVER.SEED}"]
        run_config = cfg_to_dict(cfg)
        run_config.update({"data": args.data, "split": args.split, "cfg_file": args.cfg})
        experiment = WandbExperiment(project=cfg.WANDB.PROJECT, name=run_name, config=run_config, tags=tags,
                                     entity=cfg.WANDB.ENTITY, group=cfg.WANDB.GROUP, mode=cfg.WANDB.MODE,
                                     dir=cfg.RESULT.OUTPUT_DIR)

    loader_gen = torch.Generator()
    loader_gen.manual_seed(cfg.SOLVER.SEED)
    params = {'batch_size': cfg.SOLVER.BATCH_SIZE, 'shuffle': True, 'num_workers': cfg.SOLVER.NUM_WORKERS,
              'drop_last': True, 'collate_fn': (equiban_v2.equiban_v2_collate if is_v2 else equiban.equiban_collate if is_equi else
                             functools.partial(hatinh.hatinh_collate, esm=cfg.HATINH.ESM) if cfg.METHOD == 'HaTinh' else
                             (lambda b: graph_collate_func(b, max_nodes))),
              'worker_init_fn': seed_worker, 'generator': loader_gen,
              'pin_memory': torch.cuda.is_available()}

    if not cfg.DA.USE:
        training_generator = DataLoader(train_dataset, **params)
        params['shuffle'] = False
        params['drop_last'] = False
        if not cfg.DA.TASK:
            val_generator = DataLoader(val_dataset, **params)
            test_generator = DataLoader(test_dataset, **params)
        else:
            val_generator = DataLoader(test_target_dataset, **params)
            test_generator = DataLoader(test_target_dataset, **params)
    else:
        source_generator = DataLoader(train_dataset, **params)
        target_generator = DataLoader(train_target_dataset, **params)
        n_batches = max(len(source_generator), len(target_generator))
        multi_generator = MultiDataLoader(dataloaders=[source_generator, target_generator], n_batches=n_batches)
        params['shuffle'] = False
        params['drop_last'] = False
        val_generator = DataLoader(test_target_dataset, **params)
        test_generator = DataLoader(test_target_dataset, **params)

    if (is_v3 or is_v4 or is_v5) and cfg.EQUIBAN.CONTRA_LAMBDA > 0.0 and not cfg.DA.USE:   # V3-A (lambda_contra = 0) keeps the plain shuffle loader
        sampler = equiban_v3.ContrastPairedSampler(df_tr, cfg.SOLVER.BATCH_SIZE, cfg.SOLVER.SEED, cfg.EQUIBAN.PAIR_FRAC)
        training_generator = DataLoader(train_dataset, batch_sampler=sampler, num_workers=cfg.SOLVER.NUM_WORKERS,
                                        collate_fn=params['collate_fn'], worker_init_fn=seed_worker, generator=loader_gen,
                                        pin_memory=torch.cuda.is_available())

    model = (equiban_v6.EquiBANv6(**cfg) if is_v6 else equiban_v5.EquiBANv5(**cfg) if is_v5 else equiban_v4.EquiBANv4(**cfg) if is_v4 else equiban_v3.EquiBANv3(**cfg) if is_v3 else equiban_v2.EquiBANv2(**cfg) if is_v2 else equiban.EquiBAN(**cfg) if is_equi else hatinh.HaTinh(**cfg) if cfg.METHOD == 'HaTinh' else DrugBAN(**cfg)).to(device)
    if is_equi:
        model.protein.set_table(esm_table.to(device))
        if is_v2:
            train_pos_rate = float((df_tr['Y'] == 1).mean())
            model.head.set_prior(train_pos_rate)     # b0 = logit(train positive rate) + 0.85 tanh(raw_b0)
    elif esm_table is not None:
        model.protein.table = esm_table.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")
    if experiment:
        experiment.log_parameters({"n_params": n_params})

    if cfg.DA.USE:
        if cfg["DA"]["RANDOM_LAYER"]:
            domain_dmm = Discriminator(input_size=cfg["DA"]["RANDOM_DIM"], n_class=cfg["DECODER"]["BINARY"]).to(device)
        else:
            domain_dmm = Discriminator(input_size=cfg["DECODER"]["IN_DIM"] * cfg["DECODER"]["BINARY"],
                                       n_class=cfg["DECODER"]["BINARY"]).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=cfg.SOLVER.LR)
        opt_da = torch.optim.Adam(domain_dmm.parameters(), lr=cfg.SOLVER.DA_LR)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=cfg.SOLVER.LR)

    if not cfg.SOLVER.DETERMINISTIC:
        torch.backends.cudnn.benchmark = True

    if is_equi:
        if cfg.DA.USE:
            raise NotImplementedError("EquiBAN does not support domain adaptation (DA.USE must be false)")
        ema_model = copy.deepcopy(model)     # shares the frozen ESM table through FrozenTableRef
        for p in ema_model.parameters():
            p.requires_grad_(False)
        if is_v6:
            opt = equiban_v6.build_optimizer_v6(model, cfg.SOLVER.LR, cfg.EQUIBAN.WD)
            pos_keys = equiban_v2.build_train_pos_keys(df_tr, train_dataset.smiles_map, pid_map)
            trainer = equiban_v6.EquiBANv6Trainer(model, ema_model, opt, device, training_generator, val_generator,
                                                  test_generator, pos_keys, experiment=experiment, **cfg)
        elif is_v5:
            opt = equiban_v5.build_optimizer_v5(model, cfg.SOLVER.LR, cfg.EQUIBAN.WD)
            pos_keys = equiban_v2.build_train_pos_keys(df_tr, train_dataset.smiles_map, pid_map)
            purity = (equiban_v5.build_purity_tables_v5(df_tr, train_dataset.smiles_map, pid_map, device,
                                                        floor=cfg.EQUIBAN.PURITY_FLOOR)
                      if cfg.EQUIBAN.PURITY_WEIGHT else None)
            trainer = equiban_v5.EquiBANv5Trainer(model, ema_model, opt, device, training_generator, val_generator,
                                                  test_generator, pos_keys, purity, train_pos_rate=train_pos_rate,
                                                  experiment=experiment, **cfg)
        elif is_v4:
            opt = equiban_v4.build_optimizer_v4(model, cfg.SOLVER.LR, cfg.EQUIBAN.WD)
            pos_keys = equiban_v2.build_train_pos_keys(df_tr, train_dataset.smiles_map, pid_map)
            purity = (equiban_v3.build_purity_tables(df_tr, train_dataset.smiles_map, pid_map, device)
                      if cfg.EQUIBAN.PURITY_WEIGHT else None)
            trainer = equiban_v4.EquiBANv4Trainer(model, ema_model, opt, device, training_generator, val_generator,
                                                  test_generator, pos_keys, purity, train_pos_rate=train_pos_rate,
                                                  experiment=experiment, **cfg)
        elif is_v3:
            opt = equiban_v3.build_optimizer_v3(model, cfg.SOLVER.LR, cfg.EQUIBAN.WD)
            pos_keys = equiban_v2.build_train_pos_keys(df_tr, train_dataset.smiles_map, pid_map)
            purity = (equiban_v3.build_purity_tables(df_tr, train_dataset.smiles_map, pid_map, device)
                      if cfg.EQUIBAN.PURITY_WEIGHT else None)
            trainer = equiban_v3.EquiBANv3Trainer(model, ema_model, opt, device, training_generator, val_generator,
                                                  test_generator, pos_keys, purity, experiment=experiment, **cfg)
        elif is_v2:
            opt = equiban_v2.build_optimizer_v2(model, cfg.SOLVER.LR, cfg.EQUIBAN.WD)
            pos_keys = equiban_v2.build_train_pos_keys(df_tr, train_dataset.smiles_map, pid_map)
            trainer = equiban_v2.EquiBANv2Trainer(model, ema_model, opt, device, training_generator, val_generator,
                                                  test_generator, pos_keys, experiment=experiment, **cfg)
        else:
            opt = equiban.build_optimizer(model, cfg.SOLVER.LR, cfg.EQUIBAN.WD)
            trainer = equiban.EquiBANTrainer(model, ema_model, opt, device, training_generator, val_generator,
                                             test_generator, experiment=experiment, **cfg)
    elif cfg.METHOD == 'HaTinh' and cfg.HATINH.RECIPE and not cfg.DA.USE:
        ema_model = hatinh.HaTinh(**cfg).to(device)
        ema_model.load_state_dict(model.state_dict())
        if esm_table is not None:
            ema_model.protein.table = model.protein.table
        for p in ema_model.parameters():
            p.requires_grad_(False)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.SOLVER.LR, weight_decay=cfg.HATINH.WD)
        trainer = hatinh.HaTinhTrainer(model, ema_model, opt, device, training_generator, val_generator,
                                       test_generator, experiment=experiment, **cfg)
    elif not cfg.DA.USE:
        trainer = Trainer(model, opt, device, training_generator, val_generator, test_generator, opt_da=None,
                          discriminator=None, experiment=experiment, **cfg)
    else:
        trainer = Trainer(model, opt, device, multi_generator, val_generator, test_generator, opt_da=opt_da,
                          discriminator=domain_dmm, experiment=experiment, **cfg)
    result = trainer.train()

    with open(os.path.join(cfg.RESULT.OUTPUT_DIR, "model_architecture.txt"), "w") as wf:
        wf.write(str(model))
    if experiment:
        experiment.finish()

    print()
    print(f"Directory for saving result: {cfg.RESULT.OUTPUT_DIR}")
    return result


if __name__ == '__main__':
    s = time()
    result = main()
    e = time()
    print(f"Total running time: {round(e - s, 2)}s")
