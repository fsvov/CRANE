import argparse

def main(args):
    from utils.en_train import EnConfig, EnRun

    language = 'zh' if args.dataset == 'sims' else args.language
    EnRun(EnConfig(batch_size=args.batch_size,
                   learning_rate=args.lr,
                   seed=args.seed,
                   fusion_method=args.fusion_method,
                   modality=args.modality,
                   dataset=args.dataset,
                   num_hidden_layer=args.num_hidden_layers,
                   model_save_path=args.model_save_path,
                   language=language,
                   run_cp=not args.skip_cp,
                   skip_figures=args.skip_figures,
                   checkpoint_filter=args.checkpoint_filter,
                   point_protocol=args.point_protocol,
                   scl_lambda=args.scl_lambda,
                   scl_temperature=args.scl_temperature,
                   warmup_ratio=args.warmup_ratio,
                   scl_bin_scheme=args.scl_bin_scheme,
                   scl_fine_lambda=args.scl_fine_lambda,
                   scl_coarse_lambda=args.scl_coarse_lambda,
                   corr_loss_lambda=args.corr_loss_lambda,
                   grad_accum_steps=args.grad_accum_steps,
                   head_only_epochs=args.head_only_epochs,
                   cp_seed_mode=args.cp_seed_mode))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--batch_size', type=int, default=8 , help='batch size')
    parser.add_argument('--lr', type=float, default=5e-6, help='learning rate, mosi:5e-6', )
    parser.add_argument('--fusion_method', type=str, default='v2',
                        choices=['v1', 'v2', 'v3', 'v4', 'simple_avg'],
                        help='fusion method: v2=UBG, simple_avg=unweighted text/audio mean')
    parser.add_argument('--modality', choices=['both', 'text', 'audio'], default='both',
                        help='input modality ablation: both, text only, or audio only')
    parser.add_argument('--dataset', type=str, default='mosi', help='dataset name: mosi, mosei, sims')
    parser.add_argument('--language', type=str, default='en', help='backbone language: en (MOSI/MOSEI) or zh (SIMS)')
    parser.add_argument('--num_hidden_layers', type=int, default=1, help='the number of hidden layer')
    parser.add_argument('--model_save_path', type=str, default='./saved/', help='path to save model checkpoints')
    parser.add_argument('--skip_cp', action='store_true', help='skip conformal analysis for point/classification sweeps')
    parser.add_argument('--skip_figures', action='store_true', help='skip figure generation while keeping CP summaries')
    parser.add_argument('--checkpoint_filter', type=str, default=None,
                        help='comma-separated checkpoint tags to evaluate, e.g. RH_loss,RH_acc,RH_point_rank')
    parser.add_argument('--point_protocol', choices=['crane', 'sage'], default='crane',
                        help='crane keeps valid split for CP calibration; sage uses full train + valid early stopping for non-CP point sweeps')
    parser.add_argument('--scl_lambda', type=float, default=0.0,
                        help='weight for label-bin supervised contrastive loss')
    parser.add_argument('--scl_temperature', type=float, default=0.1,
                        help='temperature for supervised contrastive loss')
    parser.add_argument('--warmup_ratio', type=float, default=0.0,
                        help='linear warmup ratio over max training steps')
    parser.add_argument('--scl_bin_scheme', choices=['fine', 'coarse'], default='fine',
                        help='label-bin scheme for supervised contrastive loss')
    parser.add_argument('--scl_fine_lambda', type=float, default=0.0,
                        help='weight for fine-bin supervised contrastive loss')
    parser.add_argument('--scl_coarse_lambda', type=float, default=0.0,
                        help='weight for coarse-bin supervised contrastive loss')
    parser.add_argument('--corr_loss_lambda', type=float, default=0.0,
                        help='weight for batch correlation loss')
    parser.add_argument('--grad_accum_steps', type=int, default=1,
                        help='optimizer step interval for gradient accumulation')
    parser.add_argument('--head_only_epochs', type=int, default=0,
                        help='extra output-head-only calibration epochs after main training')
    parser.add_argument('--cp_seed_mode', action='store_true')
    args = parser.parse_args()
    main(args)
