import argparse
import os

DEFAULT_RUNS = {
    'mosi': ('./saved/mosi/', 1e-5),
    'mosei': ('./saved/mosei/', 8e-6),
    'sims': ('./saved/sims/', 5e-6),
}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='mosi')
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--model_save_path', type=str, default=None)
    parser.add_argument('--language', type=str, default='en')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--output_alpha_levels', type=str, default='0.05,0.10,0.15,0.20')
    parser.add_argument('--cp_seed_mode', action='store_true')
    args = parser.parse_args()

    import torch
    from utils.en_train import EnConfig, EnTrainer, run_checkpoint_analyses, seed_everything
    from utils.en_model import CRANEModel
    from utils.data_loader import data_loader

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    language = 'zh' if args.dataset == 'sims' else args.language
    default_save, default_lr = DEFAULT_RUNS.get(args.dataset, (f'./saved_{args.dataset}/', 5e-6))
    save_dir = args.model_save_path or default_save
    checkpoint = args.checkpoint or os.path.join(save_dir, 'RH_loss.pth')
    lr = args.lr if args.lr is not None else default_lr

    config = EnConfig(
        seed=args.seed, batch_size=args.batch_size,
        learning_rate=lr, dataset=args.dataset,
        model_save_path=os.path.dirname(checkpoint) + os.sep,
        language=language,
        cp_seed_mode=args.cp_seed_mode,
    )
    config.output_alpha_levels = args.output_alpha_levels
    config.write_polarity_coverage = True

    seed_everything(config.seed)

    print(f"Loading data for {config.dataset}...")
    _train_loader, test_loader, es_loader, cal_loader = data_loader(
        config.batch_size, config.dataset, config.seed)

    model = CRANEModel(config).to(device)
    for param in model.audio_model.parameters():
        param.requires_grad = False
    trainer = EnTrainer(config)
    run_checkpoint_analyses(
        config, trainer, model, test_loader, es_loader, cal_loader,
        [checkpoint],
    )
    return

if __name__ == "__main__":
    main()
