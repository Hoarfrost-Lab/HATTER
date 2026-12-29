import torch
import argparse
import os
import numpy as np
import sys
import pickle
import pandas as pd
import json
#from sklearn.decomposition import PCA
#from sklearn.preprocessing import LabelEncoder

from dal_toolbox.utils import seed_everything as seed_everything2

from clean_app.src.CLEAN.utils import seed_everything
from clean_app.src.CLEAN.embedding_cache import configure_embedding_cache
from clean_app.src.CLEAN.losses import SupConHardLoss

from setup import get_CLEAN_NN, get_full_data_module, get_validation_only_data_module, DeterministicCLEANModel, setup_CLEAN_active_learning_model
from embedding import get_tokenizer_and_encoder
from train_loop import train_CLEAN_model, test_CLEAN_model
from losses import HMLC, HiMulConLoss
from active_learning_loop import train_CLEAN_model_AL, run_CLEAN_active_learning_simulation
from active_learning_update import infer_initial_pool_ids, run_CLEAN_active_learning_init_step, run_CLEAN_active_learning_update_step
from dataloader import reformat_emb
from utils import dump_seqs

RANDOM_STATE_SEED = 1234
np.random.seed(RANDOM_STATE_SEED)
torch.manual_seed(RANDOM_STATE_SEED)
seed_everything(seed=RANDOM_STATE_SEED)
seed_everything2(seed=RANDOM_STATE_SEED)
device = 'cuda' if torch.cuda.is_available() else 'cpu'

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Train a functional prediction model with various choices')
    parser.add_argument('--acquisition_space', type=str, default='embedding', choices=['embedding', 'distance'], help="What the acquisition functions score. 'embedding' (default) is the original behaviour: a softmax over the 128-d contrastive embedding, which is near-uniform for every sequence and gives a degenerate signal. 'distance' scores the negated distance to each EC cluster centre, a real posterior over ECs. Row selection is unchanged either way.")
    parser.add_argument('--no_format_esm', dest='format_esm', action='store_false', help="Treat cached .pt embeddings as bare tensors rather than ESM extract.py's dict output. Default is to unwrap via format_esm(), which is correct for anything produced by esm/scripts/extract.py. Previously this was wired to --use_old_naming_convention, an unrelated flag controlling cache filenames.")
    parser.set_defaults(format_esm=True)
    parser.add_argument('--replay_ratio', type=float, default=None, help="For --update_regime ft_integrated: how many training sequences to replay per newly acquired one. 1.0 gives a 50:50 new:replay mix, 3.0 gives 25:75, 0.33 gives 75:25. Omitted (default) replays the ENTIRE train partition -- roughly 451:1 at these batch sizes, so the new data is ~0.2% of each epoch and is effectively drowned out.")
    parser.add_argument('--replay_selection', type=str, default='uniform_ec', choices=['uniform_ec','random'], help="How replayed sequences are chosen. 'uniform_ec' spreads the budget evenly over training ECs so rare and abundant functions are rehearsed alike; 'random' is uniform over sequences, i.e. proportional to abundance.")
    parser.add_argument('--reference_set', type=str, default='train', choices=['train', 'train_plus_acquired'], help="Which sequences build the EC centroids that predictions are made against. 'train' (default) uses the train partition only: centroids still move each round because they are recomputed through the updated encoder, but an acquired sequence never joins the set it is predicted against. 'train_plus_acquired' adds acquired sequences to the reference database each round, which is what a deployed human-in-the-loop system would do.")
    parser.add_argument('--update_regime', type=str, default='scratch', choices=['scratch', 'ft_new', 'ft_integrated'], help="What each round trains on. 'scratch': the cumulative acquired pool, the published HATTER setup where the pool IS the training data. 'ft_new': only the sequences acquired this round, i.e. fine-tuning a pretrained model on new labels with no rehearsal. 'ft_integrated': the original train partition plus everything acquired, i.e. rehearsal. ft_new and ft_integrated expect --model_load_path.")
    parser.add_argument('--mining_scope', type=str, default='labeled', choices=['labeled', 'pool'], help="Where contrastive positives and negatives are drawn from during simulation. 'labeled' (default) uses train plus already-acquired pool points only; an EC with a single labelled member self-mutates until a second arrives. 'pool' restores the original behaviour, which mined from the whole pool and thereby used EC labels of unacquired data.")
    parser.add_argument('--acquisition_temperature', type=float, default=1.0, help='Softmax temperature on the negated squared EC-centroid distances. Only used with --acquisition_space distance. CLEAN is trained with a triplet margin rather than a prototypical softmax, so its distance scale is not calibrated for one; T<1 sharpens a posterior that comes out too flat.')
    parser.add_argument('--seed', type=int, default=1234, help='Random seed for numpy, torch, CLEAN and dal_toolbox. Was previously hardcoded to 1234, which made replicate runs impossible.')
    parser.add_argument('--mode', type=str, required=True, choices=['init', 'update', 'train', 'inference', 'simulation'], default='simulation', help='Stage of active learning. Init mode is for the initial points to run the experiment. Update mode is for after the experiment to query the next set of points. Train mode is simply to pre-train the model if using custom data (will not perform any active learning). Pre-training can also be done in init mode by specifying --perform_pretraining.')
    parser.add_argument('--active_type', type=str, choices=['uncertainty_sampling', 'entropy_sampling', 'margin_sampling', 'random_sampling', 'bayesian', 'BALD', 'BADGE', 'typiclust', 'QBC', 'bio-inspired'], required=True, help='Type of embedding to use')
    parser.add_argument('--train_csv_path', type=str, required=True, help='Path to the train CSV file')
    parser.add_argument('--pool_csv_path', type=str, help='Path to the unlabeled pool CSV file')
    parser.add_argument('--embedding_type', type=str, choices=['lookingglassv2', 'evo', 'esm1b', 'esm2', 'esmc', 'protgpt2'], default='esm1b', help='Type of embedding to use. esm2/esmc also require HATTER_EMBEDDER in the environment so cached embeddings are computed with the same encoder (see clean_app utils.retrieve_esm1b_embedding).')
    parser.add_argument('--input_size', type=int, default=None, help='Encoder embedding width. Default: 1280 for esm1b/esm2, 1152 for esmc (600M; pass 960 for esmc_300m).')
    parser.add_argument('--network_type', type=str, choices=['standard', 'sngp', 'cnn', 'instancenorm', 'layernorm', 'batchnorm'], default='layernorm', help='Type of embedding to use')
    parser.add_argument('--loss', type=str, choices=['triplet', 'supconh', 'himulcone'], default='triplet', help='Type of loss to use')
    parser.add_argument('--distmap_type', type=str, choices=['pvalue', 'maxsep'], default='maxsep', help='How to calculate distmap')
    parser.add_argument('--model_load_path', type=str, help='Path to the pre-trained NN')
    parser.add_argument('--cache_path', type=str, default='/distance_map/', help='Cache path for saving/loading cached embeddings')
    parser.add_argument('--emb_path', type=str, default='/esm_data/', help='Emb path for saving/loading cached embeddings')
    parser.add_argument('--num_learners', type=int, default=3, help='Number of learners (if making a committee)')
    parser.add_argument('--num_queries', type=int, default=4, help='Number of iterations to perform active learning')
    parser.add_argument('--num_instances', type=int, default=32, help='Number of instances (i.e. batch size) to grab from the pool on each iteration')
    parser.add_argument('--valid_csv_path', type=str, default=None, help='Path to the valid CSV file')
    parser.add_argument('--batch_size', type=int, default=6000, help='Batch size used to calculate embeddings and perform training')
    parser.add_argument('--knn', type=int, default=30, help='K-nearest neighbors used in dataloader.')
    parser.add_argument('--learning_rate', type=float, default=5e-4, help='Learning rate for the optimizer')
    parser.add_argument('--adaptive_rate', type=int, default=100, help='Number of epochs after which to reinitialize the optimizer')
    parser.add_argument('--hidden_size', type=int, default=512, help='Hidden layer size')
    parser.add_argument('--output_embedding_size', type=int, default=128, help='Number of classes in output layer')
    parser.add_argument('--num_train_epochs', type=int, default=3, help='Number of epochs to train on when passing training data')
    parser.add_argument('--percentage', type=float, default=None, help='Percent of train data to train on [0.0, 1.0].')
    parser.add_argument('--save_path', type=str, default='./train_dir/', help='Path to args.save_path in which to save the trained model and any specified outputs (e.g. graphs and test dataset )')
    parser.add_argument('--plot_name', type=str, default='CLEAN', help='To be used in the titles of plots.')
    parser.add_argument('--convert_from_nucleotides', action='store_true', help='Convert sequence column to amino acids if necessary for selected model')
    parser.add_argument('--generate_plots', action='store_true', help='Specifies if plots should be generated after each query iteration')
    parser.add_argument('--target_ec', type=str, default=None, help="Run the TARGET-DIRECTED protocol for this EC instead of generic acquisition. Each round the pool is first filtered to sequences the model PREDICTS to be this EC, acquisition ranks within that shortlist, and the oracle returns a yes/no assay result rather than an EC number. A yes trains the sequence toward the EC; a no pushes it away, using a masked self-variant as the positive and a true member of the EC as the negative. This is the scenario a scientist hunting one function is actually in, and it is not the same experiment as generic uncertainty sampling over the whole pool.")
    parser.add_argument('--pool_size_policy', type=str, default='clamp', choices=['clamp', 'error'], help="What to do when a strategy's size hyperparameters exceed the unlabelled pool. Reachable in ordinary use: late in a high-coverage sweep, or whenever the candidate set is restricted, as --target_ec does. 'clamp' (default) shrinks the round to what is available and logs it, which is what a deployment would do. 'error' refuses instead -- appropriate when the batch size is the experimental variable and a short round would confound it. Without this guard the failures are cryptic: topk raises 'selected index k out of range', rng.choice raises 'Cannot take a larger sample than population', and TypiClust clusters into more groups than it has points and dies inside NearestNeighbors.")
    parser.add_argument('--filter_ref', type=str, default='centroid', choices=['centroid', 'row'], help="Target-directed shortlist: rank ECs by distance to EC centroids (CLEAN's rule) or to individual labelled sequences (train + acquired).")
    parser.add_argument('--filter_k', type=int, default=1, choices=[1, 5], help="The target must be among the labels of the K nearest reference points.")
    parser.add_argument('--filter_level', type=str, default='ec4', choices=['ec4', 'hier3'], help="Whether only the exact EC counts (ec4) or anything sharing the first three levels (hier3).")
    parser.add_argument('--eval_inference', type=str, default='match', choices=['match', 'centroid', 'row'], help="Test-set inference rule: nearest EC centroid (CLEAN), nearest labelled sequence (row), or match = follow --filter_ref.")
    parser.add_argument('--n_seed_target', type=int, default=0, help="Pre-label this many known members of --target_ec before round 0. REQUIRED for the target protocol to function: the target has no EC centroid until something carrying it is labelled, so with 0 seeds the predicted-EC filter returns an empty shortlist every round and the run silently degrades to generic acquisition. Seeds are recorded as positive assays so they build the centroid and can anchor negative-assay triplets, and are logged separately so they are never counted as discoveries.")
    parser.add_argument('--eval_plan', help='Use auto or a simulation JSON file for per-test metric schedules and snapshot rounds. Overrides --eval_every and root-level simulation tests.')
    parser.add_argument('--eval_every', type=int, default=1, help="Evaluate on the test sets every Nth round instead of every round. Default 1 preserves the existing behaviour exactly. Per-round evaluation infers 60,135 test sequences and rebuilds the reference set, which is ~95%% of a round's wall time, so a full-pool sweep at batch 384 costs 25h at N=1 and about 3h at N=10 while still yielding 44 points on the curve. The final round is ALWAYS evaluated regardless of N, so the endpoint is never lost.")
    parser.add_argument('--checkpoint_and_eval', action='store_true', help='Whether to save intermediary checkpoints based on evaluation dataset performance')
    parser.add_argument('--embedding_cache_mib', type=int, default=None,
                        help='MiB of CPU embedding tensors to reuse per process. '
                             'Defaults to 512 for precomputed triplet simulations and 0 otherwise. '
                             'Use 0 to disable.')
    parser.add_argument('--precomputed', action='store_true', help='CLEAN ONLY! If the ESM embeddings and distance maps (train) were precomputed for ALL data.')
    parser.add_argument('--use_old_naming_convention', action='store_true', help='CLEAN ONLY! Use CLEAN naming convention for precomputed embeddings and distmaps.')
    parser.add_argument('--save_recomputed_embeddings', action='store_true', help='CLEAN ONLY! To save the distmaps and embeddings that are recomputed at the end of training for future use. Not yet supported.')
    parser.add_argument('--convert_AA', action='store_true', help='Convert from DNA to amino acids.')
    parser.add_argument('--perform_pretraining', action='store_true', help='CLEAN ONLY! Use the training data for additional model weight updates (pretraining) using traditional training methods. If false, train data is only for inference.')
    parser.add_argument('--perform_active_learning_pretraining', action='store_true', help='CLEAN ONLY! Use the training data for additional model weight updates (pretraining) using the specified active learning algorithm. If false, train data is only for inference.')
    parser.add_argument('--labeled', action='store_true', help='If the pool data file already contains labels from default inference. If false, inference is performed to seed the labels.')
    parser.add_argument('--test_data_path', default=None, help='Path (or paths -- can specify multiple separated by spaces) of the data files to calculate test on at each iteration', nargs='+')
    parser.add_argument('--update_and_requery', action='store_true', help='Option to query a new round of points after performing the model update. If false, will only update the model.')
    parser.add_argument('--round_number', type=int, default=-1, help='Label plots by the round number of the active learning. All files will be saved to save_path.')
    parser.add_argument('--write_sequences', action='store_true', help='Whether to write sequences associated with each selected gene ID.')
    parser.add_argument('--result_of_experiment_path', default=None, help='Path to the text file containing True/False list that matches up with the file produced in init phase.')
    parser.add_argument('--distmap_recomputed_path', default=None, help='Path to the directory where previously updated embeddings and distmaps are located.')
    parser.add_argument('--correlation_file_path', default=None, help='Only for init phase! Path to file to compute a correlation with the score from expression analysis (Liam) and the scores from the init phase of the active learner.')

    #setup stuff
    #----------------------------------------------------------------------------------#
    args = parser.parse_args()
    plan = None
    if args.eval_plan:
        from evaluation_plan import load_plan
        if args.mode != 'simulation':
            parser.error('--eval_plan applies to simulation only')
        try:
            plan = load_plan(args.eval_plan, args.test_data_path, args.target_ec)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    if args.embedding_cache_mib is None:
        use_cache = args.mode == 'simulation' and args.precomputed and args.loss == 'triplet'
        args.embedding_cache_mib = 512 if use_cache else 0
    if args.embedding_cache_mib < 0:
        parser.error('--embedding_cache_mib must be nonnegative')
    configure_embedding_cache(args.embedding_cache_mib)

    # Re-seed from --seed. The module-level block above runs at import time,
    # before argparse exists, so it can only ever apply the default; without
    # this every run used seed 1234 and replicates were impossible.
    RANDOM_STATE_SEED = args.seed
    np.random.seed(RANDOM_STATE_SEED)
    torch.manual_seed(RANDOM_STATE_SEED)
    seed_everything(seed=RANDOM_STATE_SEED)
    seed_everything2(seed=RANDOM_STATE_SEED)
    print(f'[driver] RANDOM_STATE_SEED = {RANDOM_STATE_SEED}')
    print(f'[driver] acquisition_space = {args.acquisition_space}')
    print(f'[driver] update_regime = {args.update_regime}')
    print(f'[driver] reference_set = {args.reference_set}')
    print(f'[driver] replay_ratio = {args.replay_ratio}  selection = {args.replay_selection}')
    if args.update_regime in ('ft_new', 'ft_integrated') and not args.model_load_path:
        raise SystemExit(f'--update_regime {args.update_regime} fine-tunes a pretrained model; pass --model_load_path')

    #set the embedding size hardcoded based on transformer training
    if args.embedding_type == 'esm2' or args.embedding_type == 'esm1b':
        input_size = 1280 #esm - change if loading smaller/larger checkpoint
    elif args.embedding_type == 'esmc':
        input_size = 1152 #esmc_600m; esmc_300m is 960
    elif args.embedding_type == 'protgpt2':
        input_size = 1280 #gpt
    elif args.embedding_type == 'evo':
        input_size = 512 #evo
    else:
        input_size = 768 #bert models
    if args.input_size is not None:
        input_size = args.input_size
    
    if args.loss == 'triplet':
        criterion = torch.nn.TripletMarginLoss(margin=1, reduction='mean')
    elif args.loss == 'supconh':
        criterion = SupConHardLoss #function
    elif args.loss == 'himulcone': 
        #criterion = HMLC() #leave with defaults
        criterion = HiMulConLoss() #leave with defaults

    if args.distmap_type == 'pvalue':
        maxsep = False
    else:
        maxsep = True

    if args.active_type in ['bayesian', 'BALD', 'BADGE']:
        mc_dropout = True
    else:
        mc_dropout = False

    model = get_CLEAN_NN(model_name=args.network_type, 
                         input_size=input_size, 
                         hidden_size=args.hidden_size, 
                         learning_rate=args.learning_rate, 
                         output_embedding_size=args.output_embedding_size, 
                         pretrained_weights=args.model_load_path,
                         mc_dropout=mc_dropout)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, betas=(0.9, 0.999))  # Using Adam optimizer

    #prepares active learning wrapped model
    if args.mode != 'inference' and not args.perform_pretraining:
        model = DeterministicCLEANModel(model, loss_fn=criterion, optimizer=optimizer, bayesian=mc_dropout)
        # set before the learner is constructed: PoolSizeGuard reads the module
        # global at construction time, not per query
        import wrappers as _w
        _w.POOL_SIZE_POLICY = args.pool_size_policy
        learner = setup_CLEAN_active_learning_model(active_type=args.active_type)
        if args.acquisition_space == 'distance':
            model._use_distance_logits = True

    #not supported yet FIXME
    if not args.use_old_naming_convention:
        tokenizer, encoder = get_tokenizer_and_encoder(embedding_type=args.embedding_type)    
    else:
        tokenizer, encoder = None, None #precomputed by ESM-1b

    if args.save_path is not None and not os.path.exists(args.save_path):
        os.makedirs(args.save_path)

    if args.mode == 'train' and not args.perform_pretraining and not args.perform_active_learning_pretraining:
        args.perform_pretraining = True #set standard pretraining as default if one is not specified

    #----------------------------------------------------------------------------------#

    #data loading
    #----------------------------------------------------------------------------------#
    #get training data if specified
    if args.train_csv_path is not None:
        train_data_name, train_data_path, train_datamodule = get_full_data_module(args.train_csv_path,
                                                                                  batch_size=args.batch_size,
                                                                                  precomputed=args.precomputed,
                                                                                  shuffle=True,
                                                                                  seed=RANDOM_STATE_SEED,
                                                                                  emb_dir=args.emb_path, #not supported yet 
                                                                                  cache_dir=args.cache_path, #not supported yet
                                                                                  mutate_for_training=True,
                                                                                  knn=args.knn, 
                                                                                  loss=args.loss,
                                                                                  use_old_naming_convention=args.use_old_naming_convention, 
                                                                                  percentage=args.percentage) #not supported yet
        if args.perform_pretraining: #need special dataloader
            train_dataloader = train_datamodule.get_CLEAN_dataloader(batch_size=args.batch_size, shuffle=True)

    else:
        train_data_name = train_data_path = train_datamodule = None

    #get pool data if specified
    if args.pool_csv_path is not None and args.mode == 'init':
        pool_data_name, pool_data_path, pool_datamodule = get_validation_only_data_module(args.pool_csv_path, 
                                                                                precomputed=args.precomputed, 
                                                                                emb_dir=args.emb_path)

    elif args.pool_csv_path is not None and args.mode == 'simulation':
        pool_data_name, pool_data_path, pool_datamodule = get_full_data_module(args.pool_csv_path,
                                                                                  batch_size=args.batch_size,
                                                                                  precomputed=args.precomputed,
                                                                                  shuffle=False, #I dont think it should shuffle because it will mess with the AL
                                                                                  seed=RANDOM_STATE_SEED,
                                                                                  emb_dir=args.emb_path, #not supported yet 
                                                                                  cache_dir=args.cache_path, #not supported yet
                                                                                  mutate_for_training=True,
                                                                                  knn=args.knn, 
                                                                                  loss=args.loss,
                                                                                  use_old_naming_convention=args.use_old_naming_convention) #not supported yet
    elif args.pool_csv_path is not None and args.mode == 'update':
        pool_data_name, pool_data_path, pool_datamodule = get_full_data_module(args.pool_csv_path,
                                                                               batch_size=args.batch_size,
                                                                               precomputed=args.precomputed,
                                                                               shuffle=False, #FIXME: not sure about this...need to think about it
                                                                               seed=RANDOM_STATE_SEED,
                                                                               emb_dir=args.emb_path,
                                                                               cache_dir=args.cache_path, 
                                                                               mutate_for_training=True,
                                                                               knn=args.knn,
                                                                               loss=args.loss,
                                                                               use_old_naming_convention=args.use_old_naming_convention,
                                                                               result_of_experiment_path=args.result_of_experiment_path,
                                                                               train_datamodule=train_datamodule)

    else:
        pool_data_name = pool_data_path = pool_datamodule = None

    #need to make sure train and pool ids are precomputed first so we can match order by id
    seq_path = None
    if args.active_type == 'bio-inspired':
        if args.perform_active_learning_pretraining:
            seq_path = dump_seqs(args.train_csv_path, cache_dir=args.cache_path, id_list=train_datamodule.query_dataset.full_list)
            
            if args.pool_csv_path is not None:
                alternate_seq_path = dump_seqs(args.pool_csv_path, cache_dir=args.cache_path, id_list=pool_datamodule.query_dataset.full_list) #will be set again before active learning simulation
        else:
            seq_path = dump_seqs(args.pool_csv_path, cache_dir=args.cache_path, id_list=pool_datamodule.query_dataset.full_list)

        learner.seq_path = seq_path

    if args.valid_csv_path is not None and (args.mode == 'train' or args.perform_pretraining or args.perform_active_learning_pretraining) and args.checkpoint_and_eval:
        valid_data_name, valid_data_path, valid_datamodule = get_full_data_module(args.valid_csv_path,
                                                                                  batch_size=args.batch_size,
                                                                                  precomputed=args.precomputed,
                                                                                  shuffle=False,
                                                                                  seed=RANDOM_STATE_SEED,
                                                                                  emb_dir=args.emb_path,
                                                                                  cache_dir=args.cache_path,
                                                                                  mutate_for_training=True, #must be true to calculate the loss
                                                                                  knn=args.knn,
                                                                                  loss=args.loss,
                                                                                  use_old_naming_convention=args.use_old_naming_convention)

        eval_dataloader = valid_datamodule.get_CLEAN_dataloader(batch_size=args.batch_size, shuffle=False)

    elif args.valid_csv_path is not None:
        valid_data_name, valid_data_path, valid_datamodule = get_validation_only_data_module(args.valid_csv_path, 
                                                                                            precomputed=args.precomputed, 
                                                                                            emb_dir=args.emb_path)
        eval_dataloader = None

    else:
        valid_data_name = valid_data_path = valid_datamodule = eval_dataloader = None
 
    #get any necessary testing sets
    test_data_list = []
    if args.test_data_path is not None:
        for test_csv_path in args.test_data_path:
            test_tuple = get_validation_only_data_module(test_csv_path, 
                                                         precomputed=args.precomputed, #FIXME 
                                                         emb_dir=args.emb_path)
            test_data_list.append(test_tuple)

    #----------------------------------------------------------------------------------#

    #execute train and inference modes
    #----------------------------------------------------------------------------------#

    #-----------------------performing pretraining-------------------------------------#
    if args.mode != 'inference':
        if args.perform_pretraining:
            #train_datamodule.train_mode() #not needed anymore -- specify train_dataloader above

            #------------------------------------default pretraining---------------------------------#
            model, lowest_loss_model, _ = train_CLEAN_model(model=model, 
                                                            criterion=criterion, 
                                                            optimizer=optimizer, 
                                                            train_dataloader=train_dataloader,
                                                            train_emb=reformat_emb(train_datamodule.emb, train_datamodule.ec_id_dict), 
                                                            train_distmap=train_datamodule.dist_map,
                                                            adaptive_rate=args.adaptive_rate, 
                                                            learning_rate=args.learning_rate, 
                                                            num_epochs=args.num_train_epochs, 
                                                            checkpoint_dir=args.save_path+'/train_dir/', 
                                                            checkpoint_and_eval=args.checkpoint_and_eval, 
                                                            eval_dataloader=eval_dataloader, 
                                                            generate_plots=args.generate_plots, 
                                                            train_data_path=train_data_path, 
                                                            eval_data_path=valid_data_path, 
                                                            train_filename=train_data_name, 
                                                            eval_filename=valid_data_name, 
                                                            batch_size=args.batch_size, 
                                                            shuffle=True,
                                                            _format_esm=args.format_esm,
                                                            maxsep=maxsep,
                                                            loss=args.loss,
                                                            model_name=args.plot_name)

        #---------------------------active learning inspired pretraining-------------------------#
        elif args.perform_active_learning_pretraining:
            model, lowest_loss_model, _ = train_CLEAN_model_AL(model, 
                    criterion, 
                    optimizer, 
                    learner, 
                    train_datamodule, 
                    loss=args.loss, 
                    eval_dataloader=eval_dataloader, 
                    num_epochs=args.num_train_epochs, 
                    batch_size=args.batch_size, 
                    generate_plots=args.generate_plots, 
                    save_path=args.save_path+'/train_dir/', 
                    adaptive_rate=args.adaptive_rate, #not currently supported 
                    learning_rate=args.learning_rate, 
                    checkpoint_and_eval=args.checkpoint_and_eval, 
                    train_data_path=train_data_path, 
                    eval_data_path=valid_data_path, 
                    train_filename=train_data_name, 
                    eval_filename=valid_data_name, 
                    save_recomputed_embeddings=args.save_recomputed_embeddings, #not supported yet
                    maxsep=maxsep, 
                    emb_dir=args.emb_path, 
                    cache_dir=args.cache_path, 
                    knn=args.knn, 
                    _format_esm=args.format_esm,
                    model_name=args.plot_name)

        #-------------------------------evaluate pretraining performance--------------------------------#
        if args.checkpoint_and_eval and (args.perform_active_learning_pretraining or args.perform_pretraining) and lowest_loss_model != None:
            for (test_data_name, test_data_path, test_data) in test_data_list:
                test_CLEAN_model(model=lowest_loss_model, 
                                train_data_path=train_data_path, 
                                test_data_path=test_data_path, 
                                device=device, 
                                train_name=train_data_name, 
                                test_name=test_data_name, 
                                checkpoint_dir=args.save_path+'/train_dir/', 
                                metrics_save_path=test_data_name+'_lowest_loss_metrics.json',
                                train_emb=reformat_emb(train_datamodule.emb, train_datamodule.ec_id_dict),
                                emb_out_dir=args.emb_path,
                                _format_esm=args.format_esm,
                                maxsep=maxsep,
                                model_name=args.plot_name)

    #-----------------------------------perform inference---------------------------------------#
    if args.perform_pretraining or args.perform_active_learning_pretraining or args.mode == 'inference':
        if args.mode == 'inference':
            checkpoint_dir = args.save_path
        else:
            checkpoint_dir = args.save_path+'/train_dir/'

        for (test_data_name, test_data_path, test_data) in test_data_list:
            test_CLEAN_model(model=model, 
                         train_data_path=train_data_path, 
                         test_data_path=test_data_path, 
                         device=device, 
                         train_name=train_data_name, 
                         test_name=test_data_name, 
                         checkpoint_dir=checkpoint_dir, 
                         metrics_save_path=test_data_name+'_metrics.json',
                         train_emb=reformat_emb(train_datamodule.emb, train_datamodule.ec_id_dict),
                         emb_out_dir=args.emb_path,
                         _format_esm=args.format_esm,
                         maxsep=maxsep,
                         model_name=args.plot_name)

    #------------------------exit early from train/inference modes------------------------------#
    if args.mode == 'train' or args.mode == 'inference':
        quit()


    #----------------------------begin active learning modes-----------------------------------#

    #specific case for bio-inspired learner
    if args.perform_active_learning_pretraining and args.active_type == 'bio-inspired':
        learner.seq_path = alternate_seq_path #update where to pull sequences for computing smith waterman distance

    #need to now convert the model to AL type
    if args.perform_pretraining:
        model = DeterministicCLEANModel(model, loss_fn=criterion, optimizer=optimizer, bayesian=mc_dropout)
        learner = setup_CLEAN_active_learning_model(active_type=args.active_type)

    #execute simulation mode
    #-------------------------------------------------------------------------------------------#

    # model may have been (re)wrapped by either of the two DeterministicCLEANModel
    # construction sites above, so set the flag here where all paths converge.
    if args.acquisition_space == 'distance':
        model._use_distance_logits = True
        model.acquisition_temperature = args.acquisition_temperature

    if args.mining_scope == 'labeled' and pool_datamodule is not None:
        pool_datamodule._use_labeled_mining = True

    if args.mode == 'simulation': 
        if args.generate_plots:
            id_list = np.array(pickle.load(open(pool_data_path+'/'+args.cache_path+'/'+pool_data_name+'_ids.pkl', 'rb')))
            ec_list = np.array(pickle.load(open(pool_data_path+'/'+args.cache_path+'/'+pool_data_name+'_ecs.pkl', 'rb')))
            pool_embeddings = pickle.load(open(pool_data_path+'/'+args.cache_path+'/'+pool_data_name+'_esm.pkl', 'rb')).to(device=device, dtype=torch.float32).cpu()

            pca = PCA(n_components=2).fit(pool_embeddings)
            le = LabelEncoder().fit(ec_list)
            plot_tuple = (id_list, pool_embeddings, ec_list)
        else:
            pca=None
            plot_tuple=None
            le = None

        #running active learning simulation post-training
        model, lowest_loss_model, _ = run_CLEAN_active_learning_simulation(model, 
                                   criterion, 
                                   optimizer, 
                                   learner, 
                                   train_datamodule, 
                                   pool_datamodule, 
                                   loss=args.loss,
                                   eval_dataloader=eval_dataloader, 
                                   test_data_list=test_data_list,
                                        eval_every=args.eval_every, eval_plan=plan,
                                        target_ec=args.target_ec,
                                        n_seed_target=args.n_seed_target,
                                        seed=args.seed,
                                        filter_ref=args.filter_ref, filter_k=args.filter_k, filter_level=args.filter_level,
                                        eval_inference=(args.filter_ref if args.eval_inference == 'match' else args.eval_inference),
                                        update_regime=args.update_regime,
                                        reference_set=args.reference_set,
                                        replay_ratio=args.replay_ratio,
                                        replay_selection=args.replay_selection,
                                   n_instances=args.num_instances, 
                                   n_queries=args.num_queries, 
                                   generate_plots=args.generate_plots, 
                                   save_path=args.save_path, 
                                   adaptive_rate=args.adaptive_rate, #not supported yet
                                   learning_rate=args.learning_rate, 
                                   checkpoint_and_eval=args.checkpoint_and_eval, 
                                   emb_dir=args.emb_path,
                                   cache_dir=args.cache_path,
                                   train_data_path=train_data_path, 
                                   eval_data_path=valid_data_path, 
                                   pool_data_path=pool_data_path, 
                                   train_filename=train_data_name, 
                                   eval_filename=valid_data_name, 
                                   pool_filename=pool_data_name, 
                                   maxsep=maxsep,
                                   pca=pca, 
                                   label_encoder=le, 
                                   plot_tuple=plot_tuple, 
                                   model_name=args.plot_name,
                                   _format_esm=args.format_esm,
                                   save_recomputed_embeddings=args.save_recomputed_embeddings) #not supported yet

        # Explicit plans own simulation testing, including final-round tests.
        # Do not add the legacy train-only centroid pass after a scheduled run.
        if plan is not None:
            sys.exit(0)

        if args.checkpoint_and_eval and lowest_loss_model != None:
            for (test_data_name, test_data_path, test_data) in test_data_list:
                test_CLEAN_model(model=lowest_loss_model, 
                                train_data_path=train_data_path, 
                                test_data_path=test_data_path, 
                                device=device, 
                                train_name=train_data_name, 
                                test_name=test_data_name, 
                                checkpoint_dir=args.save_path, 
                                metrics_save_path=test_data_name+'_lowest_loss_metrics.json',
                                train_emb=reformat_emb(train_datamodule.emb, train_datamodule.ec_id_dict),
                                emb_out_dir=args.emb_path,
                                _format_esm=args.format_esm,
                                maxsep=maxsep,
                                model_name=args.plot_name)

        for (test_data_name, test_data_path, test_data) in test_data_list:
            test_CLEAN_model(model=model, 
                         train_data_path=train_data_path, 
                         test_data_path=test_data_path, 
                         device=device, 
                         train_name=train_data_name, 
                         test_name=test_data_name, 
                         checkpoint_dir=args.save_path, 
                         metrics_save_path=test_data_name+'_metrics.json',
                         train_emb=reformat_emb(train_datamodule.emb, train_datamodule.ec_id_dict),
                         emb_out_dir=args.emb_path,
                         _format_esm=args.format_esm,
                         maxsep=maxsep,
                         model_name=args.plot_name)


        quit() #exit after simulation


    #execute init mode
    #-------------------------------------------------------------------------------------------#

    if args.mode == 'init':
        #-------------------------------------infer labels-----------------------------------------#
        if not args.labeled:
            new_pool_labels_path = infer_initial_pool_ids(train_data_name, 
                                                            pool_data_name, 
                                                            model, 
                                                            train_data_path=train_data_path, 
                                                            pool_data_path=pool_data_path, 
                                                            pretrained_weights=args.model_load_path, 
                                                            save_path=args.save_path, 
                                                            train_emb=reformat_emb(train_datamodule.emb, train_datamodule.ec_id_dict),
                                                            maxsep=maxsep, 
                                                            emb_dir=args.emb_path, 
                                                            use_old_naming_convention=args.use_old_naming_convention)
        else:
            new_pool_labels_path = args.pool_csv_path
    
        if args.generate_plots:
            new_pool_data_name = new_pool_labels_path.split('/')[-1].split('.csv')[0]

            if args.use_old_naming_convention:
                id_list = np.array(pickle.load(open(pool_data_path+'/'+args.cache_path+'/'+new_pool_data_name+'_ids.pkl', 'rb')))
                ec_list = np.array(pickle.load(open(pool_data_path+'/'+args.cache_path+'/'+new_pool_data_name+'_ecs.pkl', 'rb')))
                pool_embeddings = pickle.load(open(pool_data_path+'/'+args.cache_path+'/'+new_pool_data_name+'_esm.pkl', 'rb')).to(device=device, 
                        dtype=torch.float32).cpu()
            else:
                id_list = np.array(pickle.load(open(pool_data_path+'/'+args.cache_path+'/'+new_pool_data_name+'_ids.pkl', 'rb')))
                ec_list = np.array(pickle.load(open(pool_data_path+'/'+args.cache_path+'/'+new_pool_data_name+'_ecs.pkl', 'rb')))
                pool_embeddings = pickle.load(open(pool_data_path+'/'+args.cache_path+'/'+new_pool_data_name+'_emb.pkl', 'rb')).to(device=device, 
                        dtype=torch.float32).cpu()

            pca = PCA(n_components=2).fit(pool_embeddings)
            le = LabelEncoder().fit(ec_list)
            plot_tuple = (id_list, pool_embeddings, ec_list)
        else:
            pca=None
            plot_tuple=None
            le = None

        #------------------------------fix dataloader to have infered labels----------------------------#
        pool_data_name, pool_data_path, pool_datamodule = get_full_data_module(new_pool_labels_path,
                                                                            batch_size=1, #previously was 1 but should consider changing
                                                                            precomputed=True,
                                                                            shuffle=False,
                                                                            seed=RANDOM_STATE_SEED,
                                                                            emb_dir=args.emb_path, #not supported yet 
                                                                            cache_dir=args.cache_path, #not supported yet
                                                                            mutate_for_training=True,
                                                                            knn=args.knn, 
                                                                            loss=args.loss,
                                                                            compute_distmaps_only=True,
                                                                            train_mode=False,
                                                                            use_old_naming_convention=args.use_old_naming_convention) #not supported yet

        #-----------------------------setup code to plot queried points---------------------------------#
        if args.generate_plots:
            id_list = np.array(pickle.load(open(pool_data_path+args.cache_path+pool_data_name+'_ids.pkl', 'rb')))
            ec_list = np.array(pickle.load(open(pool_data_path+args.cache_path+pool_data_name+'_ecs.pkl', 'rb')))
            pool_embeddings = pickle.load(open(pool_data_path+args.cache_path+pool_data_name+'_esm.pkl', 'rb')).to(device=device, dtype=torch.float32).cpu()
            
            pca = PCA(n_components=2).fit(pool_embeddings)
            le = LabelEncoder().fit(ec_list)
            plot_tuple = (id_list, pool_embeddings, ec_list)
        else:
            pca=None
            plot_tuple=None
            le = None

        #---------------------------query initial (round 0) points and save-----------------------------#
        run_CLEAN_active_learning_init_step(model, 
                                            learner, 
                                            train_datamodule=train_datamodule,
                                            pool_datamodule=pool_datamodule, 
                                            train_data_path=train_data_path, 
                                            pool_data_path=pool_data_path, 
                                            train_filename=train_data_name,
                                            pool_filename=pool_data_name,
                                            n_instances=args.num_instances, 
                                            save_path=args.save_path, 
                                            generate_plots=args.generate_plots, 
                                            pca=pca, 
                                            label_encoder=le, 
                                            plot_tuple=plot_tuple,
                                            AL_round=args.round_number,
                                            correlation_file=args.correlation_file_path)

        #------------------------write sequences associated with queries------------------------------#
        if args.write_sequences:
            infer_df = pd.read_csv(args.save_path+'/infer_ids.tsv', sep='\t', header=0)
            seq_df = pd.read_csv(args.pool_csv_path, sep='\t', header=0)

            seqs = []
            for entry in infer_df['Entry']:
                seqs.append(seq_df.loc[seq_df['Entry'] == entry, 'Sequence'].item())

            assert(len(seqs) == len(infer_df))
            infer_df['Sequence'] = seqs

            infer_df.to_csv(args.save_path+'/infer_ids.tsv', sep='\t', header=True, index=False)

    #execute update mode
    #---------------------------------------------------------------------------------------------#
    elif args.mode == 'update':

        if args.distmap_recomputed_path is not None:
            distmap_path = args.distmap_recomputed_path
        else:
            distmap_path = pool_data_path+'/'+args.cache_path+'/'

        #-----------------------------setup code to plot queried points---------------------------------#
        if args.generate_plots:
            if args.use_old_naming_convention:
                id_list = np.array(pickle.load(open(distmap_path+pool_data_name+'_ids.pkl', 'rb')))
                ec_list = np.array(pickle.load(open(distmap_path+pool_data_name+'_ecs.pkl', 'rb')))
                pool_embeddings = pickle.load(open(distmap_path+pool_data_name+'_esm.pkl', 'rb')).to(device=device, dtype=torch.float32).cpu()
            else:
                id_list = np.array(pickle.load(open(distmap_path+pool_data_name+'_ids.pkl', 'rb')))
                ec_list = np.array(pickle.load(open(distmap_path+pool_data_name+'_ecs.pkl', 'rb')))
                pool_embeddings = pickle.load(open(distmap_path+pool_data_name+'_emb.pkl', 'rb')).to(device=device, dtype=torch.float32).cpu()

            pca = PCA(n_components=2).fit(pool_embeddings)
            le = LabelEncoder().fit(ec_list)
            plot_tuple = (id_list, pool_embeddings, ec_list)
        else:
            pca=None
            plot_tuple=None
            le = None

        #------------------------------update points from previous round-------------------------------#
        if args.model_load_path is not None:
            _model_name = args.model_load_path.rpartition('/')[-1].split('.pth')[0]

        new_train_datamodule, new_pool_datamodule, new_plot_tuple = run_CLEAN_active_learning_update_step(model,
                                              criterion,
                                              optimizer,
                                              learner,
                                              train_datamodule=train_datamodule,
                                              pool_datamodule=pool_datamodule,
                                              eval_dataloader=eval_dataloader,
                                              test_data_list=test_data_list,
                                              save_path=args.save_path,
                                              adaptive_rate=args.adaptive_rate,
                                              learning_rate=args.learning_rate,
                                              checkpoint_and_eval=args.checkpoint_and_eval,
                                              generate_plots=args.generate_plots,
                                              train_data_path=train_data_path,
                                              eval_data_path=valid_data_path,
                                              pool_data_path=pool_data_path,
                                              train_filename=train_data_name,
                                              eval_filename=valid_data_name,
                                              pool_filename=pool_data_name,
                                              pca=pca,
                                              label_encoder=le,
                                              plot_tuple=plot_tuple,
                                              save_recomputed_embeddings=args.save_recomputed_embeddings,
                                              cache_dir=args.cache_path, 
                                              emb_dir=args.emb_path, 
                                              maxsep=maxsep, 
                                              loss=args.loss, 
                                              AL_round=args.round_number, 
                                              use_old_naming_convention=args.use_old_naming_convention,
                                              model_name=_model_name)

        #---------------------------perform second init step to repeat the active learning------------------------------#
        if args.update_and_requery:
            if args.generate_plots:
                id_list, pool_embeddings, ec_list = new_plot_tuple

                pca = PCA(n_components=2).fit(pool_embeddings)
                le = LabelEncoder().fit(ec_list)
            
            run_CLEAN_active_learning_init_step(model,
                                                learner,
                                                train_datamodule=new_train_datamodule,
                                                pool_datamodule=new_pool_datamodule,
                                                train_data_path=train_data_path,
                                                pool_data_path=pool_data_path,
                                                train_filename=train_data_name,
                                                pool_filename=pool_data_name,
                                                n_instances=args.num_instances,
                                                save_path=args.save_path,
                                                generate_plots=args.generate_plots,
                                                pca=pca,
                                                label_encoder=le,
                                                plot_tuple=new_plot_tuple,
                                                AL_round=args.round_number)
            
        #------------------------write sequences associated with queries------------------------------#
        if args.write_sequences:
            infer_df = pd.read_csv(args.save_path+'/infer_ids.tsv', sep='\t', header=0)
            seq_df = pd.read_csv(args.pool_csv_path, sep='\t', header=0)

            seqs = []
            for entry in infer_df['Entry']:
                seqs.append(seq_df.loc[seq_df['Entry'] == entry, 'Sequence'].item())

            assert(len(seqs) == len(infer_df))
            infer_df['Sequence'] = seqs

            infer_df.to_csv(args.save_path+'/infer_ids.tsv', sep='\t', header=True, index=False)

