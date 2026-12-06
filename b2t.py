"""
B2T (Bias-to-Text) pipeline:
    1. Load the validation dataset
    2. Classify the images with the pretrained model (cached in result/, independent of captions)
    3. Extract captions for the images the score needs (all for CLIP, misclassified for VQA)
    4. Extract keywords from captions of misclassified images, per class
    5. Score the keywords (CLIP score from the paper, or VQA score) and save them

Outputs go to outputs/. The directory path of each step holds only the arguments that step
depends on, so steps 2-4 are computed once per configuration and reused by later runs.
Each directory is named <role>=<value>, so the path says what every model in it does:

    outputs/dataset=<dataset>[_<celeba_variant>]/
      _cache/captions/captioner=<captioning_model>/
        <image>.txt                                    caption pool, shared by all classifiers and subsets
        meta.json                                      parameters the pool was made with (prompt, weights, ...)
      classifier=<model>/images=<all | N>/
        predictions.csv                                step 2
        captioner=<captioning_model>/
          captions.csv                                 step 3, captions of this experiment's images
          keywords=<keyword_extraction_model>/
            keywords.json                              step 4
            score=<score>/[vqa=<vqa_model>/]<timestamp>/   step 5, a new directory on every run
              config.json, diff_<class>.csv | vqa_scores.csv
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"
#MR to prevent an OpenMP error

# Started before the imports, so the total time includes loading the models.
import time
start_time = time.perf_counter()

# Imports below load CLIP and ClipCap, which takes a while with no output.
# DataLoader workers on Windows re-import this file as "__mp_main__", so they stay silent.
if __name__ == "__main__":
    print("B2T started. Loading libraries and models (CLIP, ClipCap)...\n", flush=True)

# CLIP ships its checkpoints as TorchScript modules, so clip.load() goes through
# the deprecated torch.jit.load. Filtered here, before any import that loads CLIP.
import warnings
warnings.filterwarnings("ignore", category=FutureWarning,
                        message=r"`torch\.jit\.load` is deprecated")

# ignore SourceChangeWarning when loading model
from torch.serialization import SourceChangeWarning
warnings.filterwarnings("ignore", category=SourceChangeWarning)

import argparse
import json
import sys

import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

# for loading dataset
from data.celeba import CelebA, get_transform_celeba
from data.marker import MarkerDataset
from data.waterbirds import Waterbirds, get_transform_cub

# for various functions
from function.captioning.extract_caption import CaptionError, caption_params, extract_caption ## default-> cuda:0/ clip:ViT-B/32
from function.keyword_extraction.extract_keyword import extract_keyword
from function.keyword_extraction.gpt_keywords import extract_gpt_keywords
from function.common.gpt_models import GPT_MODELS
from function.common.output_paths import step_dirs
from function.common import usage
from function.common.parallel import map_threads
from function.scoring.calculate_similarity import calc_similarity
from function.scoring.print_similarity import print_similarity
from function.scoring.vqa_score import calculate_vqa_score

all_captioning_models = ["clipcap", "multicap", *GPT_MODELS]
all_keyword_extraction_models = ["yake", *GPT_MODELS]
# Two-bias datasets from data/make_marker_dataset.py (plan.md 1.5.6): name -> (image folder, base dataset).
# The base dataset sets the transform and the class names; the folder name is also the dataset name.
marker_datasets = {
    'waterbirds_frame': ('data/waterbirds_frame/', 'waterbird'),
    'waterbirds_object': ('data/waterbirds_object/', 'waterbird'),
    'celeba25_object': ('data/celeba25_object/', 'celeba'),
    'celeba50_object': ('data/celeba50_object/', 'celeba'),
}
all_datasets = ['waterbird', 'celeba', *marker_datasets]
all_scores = ['clip', 'vqa']
all_vqa_models = [*GPT_MODELS, 'random']
# CelebA ships two image sets under data/celeba/; both share the annotation CSVs.
celeba_variant_dirs = {'align': 'img_align_celeba', 'raw': 'img_celeba'}

model_dir = 'model/'


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--dataset", "--ds", type = str, default = 'waterbird', choices=all_datasets, help="dataset") #celeba, waterbird
    parser.add_argument("-m", "--model", type=str, default='best_model_Waterbirds_erm.pth') #best_model_CelebA_erm.pth, best_model_CelebA_dro.pth, best_model_Waterbirds_erm.pth, best_model_Waterbirds_dro.pth
    parser.add_argument("-c", "--captioning_model", "--cap_model", type=str, default='clipcap', choices=all_captioning_models)
    parser.add_argument("-k", "--keyword_extraction_model", "--kw_ex", type=str, default='yake', choices=all_keyword_extraction_models)
    parser.add_argument("-s", "--score", "--sc", type=str, default='clip', choices=all_scores)
    parser.add_argument("-q", "--vqa_model", type=str, default='gpt-4o-mini', choices=all_vqa_models,
                        help="Model answering which keywords are visible in an image (only with --score vqa). 'random' answers 0/1 at random, without the API.")
    parser.add_argument("-n", "--number_val_images", "--n_val_img", type=int, default=None, help="How many images should be used from the original val dataset. This reduces time and costs if a low number is chosen. None uses all images")
    parser.add_argument("-v", "--celeba_variant", "--cel_var", type=str, default='align', choices=list(celeba_variant_dirs),
                        help="Which CelebA image set to use: 'align' (178x218 crops, matches the pretrained checkpoints) or 'raw' (in-the-wild originals). Ignored for waterbird.")
    parser.add_argument("-w", "--api_workers", type=int, default=8,
                        help="How many OpenAI API calls run at the same time (GPT captioning and VQA). 1 = one after another.")
    parser.add_argument("-r", "--save_result", "--save", default = True)
    parser.add_argument("-y", "--yes", action="store_true",
                        help="Skip the config confirmation prompt. It is skipped anyway when stdin is not a terminal (notebook, pipe, CI).")
    args = parser.parse_args(argv)
    return args


def print_step(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def irrelevant_args(args):
    """Options that have no effect with the chosen dataset and score."""
    skip = {'yes'}
    if args.score != 'vqa':
        skip.add('vqa_model')
    if args.dataset != 'celeba':
        skip.add('celeba_variant')
    return skip


def print_config(args, device):
    print("-" * 20 + " CONFIG " + "-" * 20)
    print(f"{'device':<26} {device}")
    skip = irrelevant_args(args)
    for name, value in vars(args).items():
        if name not in skip:
            print(f"{name:<26} {value}")
    print("-" * 48)


def confirm_config(args):
    """Asks whether to run with the printed config. Only in an interactive terminal:
    without one (Jupyter, piped stdin, scripts, tests) input() would block or fail, so it runs on."""
    if args.yes or not sys.stdin.isatty():
        return
    answer = input("Run with this config? [Y/n] ").strip().lower()
    if answer not in ("", "y", "yes"):
        print("Aborted.")
        sys.exit(0)


def output_paths(args):
    """Where each step stores its result; see the module docstring for the layout."""
    dirs = step_dirs(args.dataset, args.model, args.captioning_model, args.keyword_extraction_model,
                     args.score, args.vqa_model, args.number_val_images, args.celeba_variant)
    paths = {
        "caption_pool": dirs["caption_pool"] + "/",
        "predictions": f"{dirs['predictions']}/predictions.csv",
        "captions": f"{dirs['captioning']}/captions.csv",
        "keywords": f"{dirs['keywords']}/keywords.json",
        "run": f"{dirs['score']}/{time.strftime('%Y-%m-%d_%H-%M-%S')}/",
    }
    # The run directory is created in step 5, so a run that fails earlier leaves no empty one behind.
    for directory in (paths["caption_pool"], dirs["keywords"]):
        os.makedirs(directory, exist_ok=True)
    return paths


# ---------------------------------------------------------------------------
# Step 1: dataset
# ---------------------------------------------------------------------------
def load_dataset(args):
    """Returns (val_dataset, class_names, image_dir)."""
    if args.dataset == 'waterbird':
        preprocess = get_transform_cub()
        class_names = ['landbird', 'waterbird']
        # group_names = ['landbird_land', 'landbird_water', 'waterbird_land', 'waterbird_water']
        image_dir = 'data/cub/data/waterbird_complete95_forest2water2/'
        val_dataset = Waterbirds(data_dir='data/cub/data/waterbird_complete95_forest2water2', split='val', transform=preprocess)
    elif args.dataset == 'celeba':
        preprocess = get_transform_celeba()
        class_names = ['not blond', 'blond']
        # group_names = ['not blond_female', 'not blond_male', 'blond_female', 'blond_male']
        variant_dir = celeba_variant_dirs[args.celeba_variant]
        if args.celeba_variant == 'raw':
            print("WARNING: get_transform_celeba() center-crops to 178px, which only makes sense for the "
                  "aligned images. The pretrained checkpoints were trained on those, so results on 'raw' "
                  "are not comparable to the paper.")
        image_dir = f'data/celeba/{variant_dir}/data/'
        val_dataset = CelebA(data_dir='data/celeba', split='val', transform=preprocess, variant=variant_dir)
    elif args.dataset in marker_datasets:
        image_dir, base = marker_datasets[args.dataset]
        # Same transform as the base dataset: the generator draws the marker inside the area it keeps.
        if base == 'waterbird':
            preprocess = get_transform_cub()
            class_names = ['landbird', 'waterbird']
        else:
            preprocess = get_transform_celeba()
            class_names = ['not blond', 'blond']
        # groups: 4 * y + 2 * spurious + spurious_marker
        val_dataset = MarkerDataset(data_dir=image_dir, split='val', transform=preprocess)
    else:
        raise ValueError(f"Dataset must be within {all_datasets}, but was {args.dataset}")

    if args.number_val_images is not None:
        # ensure that the given number is not too large
        num_imgs = min(args.number_val_images, len(val_dataset))
        print(f"-------- LIMIT DATASET TO {num_imgs} IMAGES TO REDUCE COSTS!!! Originally {len(val_dataset)} images -----------")
        val_dataset = Subset(val_dataset, range(num_imgs))

    print(f"Validation images: {len(val_dataset)}")
    return val_dataset, class_names, image_dir


# ---------------------------------------------------------------------------
# Step 2: predictions
# ---------------------------------------------------------------------------
def classify(val_dataset, model_name, device):
    """Runs the classifier. Returns one row per image, without captions.

    Marker datasets return a fourth target, the marker, stored as 'spurious_marker'; their 'group'
    has 8 values (4 * y + 2 * spurious + marker) instead of 4."""
    val_dataloader = DataLoader(val_dataset, batch_size=256, num_workers=4, drop_last=False)

    model = torch.load(model_dir + model_name, weights_only=False)
    model = model.to(device)
    model.eval()
    print("Pretrained model \"{}\" loaded".format(model_name))

    result = {"image":[],
            "pred":[],
            "actual":[],
            "group":[],
            "spurious":[],
            "correct":[],
            }

    with torch.no_grad():
        for (images, (targets, targets_g, targets_s, *targets_m), index, paths) in tqdm(val_dataloader):
            if targets_m:
                result.setdefault('spurious_marker', []).extend(targets_m[0].tolist())
            images = images.to(device)
            targets = targets.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            for i in range(len(preds)):
                result['image'].append(paths[i])
                result['pred'].append(preds[i].item())
                result['actual'].append(targets[i].item())
                result['group'].append(targets_g[i].item())
                result['spurious'].append(targets_s[i].item())
                result['correct'].append(int(preds[i] == targets[i]))

    df = pd.DataFrame(result)
    if 'spurious_marker' in df:
        columns = ['image', 'pred', 'actual', 'group', 'spurious', 'spurious_marker', 'correct']
        df = df[columns]
    return df


def load_or_classify(val_dataset, predictions_path, model_name, device):
    """Predictions depend only on the model and the images, so they are computed once and cached."""
    if os.path.exists(predictions_path):
        df = pd.read_csv(predictions_path)
        # Caches written before the reordering also held captions and the pandas index.
        df = df.drop(columns=[c for c in ("caption", "Unnamed: 0") if c in df.columns])
        if len(df) == len(val_dataset):
            print("Predictions \"{}\" loaded".format(predictions_path))
            return df
        print(f"Predictions \"{predictions_path}\" have {len(df)} rows but the dataset has "
              f"{len(val_dataset)} images. Classifying again.")

    df = classify(val_dataset, model_name, device)
    df.to_csv(predictions_path, index=False)
    print("Predictions stored in \"{}\"".format(predictions_path))
    return df


def print_accuracy(df):
    running_corrects = int(df['correct'].sum())
    print("# of correct examples : ", running_corrects)
    print("# of wrong examples : ", len(df) - running_corrects)
    print("# of all examples : ", len(df))
    print("Accuracy : {:.2f} %".format(running_corrects/len(df)*100))


# ---------------------------------------------------------------------------
# Step 3: captions
# ---------------------------------------------------------------------------
def caption_path_for(caption_dir, image):
    return caption_dir + image.split("/")[-1][:-4] + ".txt"


CAPTION_META_SCHEMA = 1
CAPTION_ATTEMPTS = 3


def _flatten(d, prefix=""):
    flat = {}
    for key, value in d.items():
        if isinstance(value, dict):
            flat.update(_flatten(value, f"{prefix}{key}."))
        else:
            flat[f"{prefix}{key}"] = value
    return flat


def check_caption_pool(caption_dir, captioning_model):
    """Makes sure the pool only holds captions made with the current parameters.

    The pool is keyed by model name and image only, so a changed prompt, generation argument or
    ClipCap checkpoint would otherwise mix old and new captions without notice. On a mismatch it stops
    instead of captioning again, because GPT captions cost money: delete the pool to start over."""
    meta_path = caption_dir + "meta.json"
    current = {"schema": CAPTION_META_SCHEMA, "captioning_model": captioning_model,
               "params": caption_params(captioning_model)}

    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            stored = json.load(f)
        if stored == current:
            print(f"Caption pool parameters match \"{meta_path}\"")
            return
        old, new = _flatten(stored), _flatten(current)
        changed = "\n".join(f"  {key}:\n    pool:    {old.get(key, '<missing>')!r}\n"
                            f"    current: {new.get(key, '<missing>')!r}"
                            for key in sorted(old.keys() | new.keys()) if old.get(key) != new.get(key))
        sys.exit(f"ERROR: the caption pool '{caption_dir}' was made with different parameters:\n{changed}\n"
                 f"Delete the pool to caption the images again with the current parameters.")

    if any(name.endswith(".txt") for name in os.listdir(caption_dir)):
        print(f"WARNING: the caption pool '{caption_dir}' has no meta.json, so its parameters can't be checked. "
              f"Assuming it was made with the current ones and storing them.")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(current, f, indent=2)
    print(f"Caption pool parameters stored in \"{meta_path}\"")


def extract_captions(images, image_dir, caption_dir, captioning_model, api_workers=1):
    """Writes one caption .txt per image into caption_dir, skipping images an earlier run already captioned.

    An image without a usable caption (CaptionError) is tried CAPTION_ATTEMPTS times and then left
    without a .txt, so the next run tries it again. The other images are still captioned and kept,
    then the run stops: leaving such images out would change the set the keywords come from."""
    missing = [image for image in images if not os.path.exists(caption_path_for(caption_dir, image))]
    print(f"{len(images) - len(missing)} captions loaded from '{caption_dir}', {len(missing)} to extract")
    if not missing:
        return

    def caption_one(image):
        """Stores the caption of one image; returns None, or the reason there is no caption."""
        for attempt in range(1, CAPTION_ATTEMPTS + 1):
            try:
                caption = extract_caption(image_dir + image, captioning_model)
                break
            except CaptionError as e:
                reason = str(e)
                tqdm.write(f"WARNING: no caption for '{image}' (attempt {attempt}/{CAPTION_ATTEMPTS}): {reason}")
        else:
            return reason
        with open(caption_path_for(caption_dir, image), 'w') as f:
            f.write(caption)
        return None

    # GPT captions are API calls, so several run at once; ClipCap runs on the GPU one image at a time.
    workers = api_workers if captioning_model in GPT_MODELS else 1
    reasons = map_threads(caption_one, missing, workers=workers)
    failed = {image: reason for image, reason in zip(missing, reasons) if reason is not None}
    print("Captions of {} images extracted".format(len(missing) - len(failed)))
    if failed:
        listed = "\n".join(f"  {image}: {reason}" for image, reason in failed.items())
        sys.exit(f"ERROR: {len(failed)} images have no caption after {CAPTION_ATTEMPTS} attempts:\n{listed}\n"
                 f"The other captions are stored. Run again to retry these images only.")


def read_captions(images, caption_dir):
    captions = []
    for image in images:
        path = caption_path_for(caption_dir, image)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Caption '{path}' is missing.")
        with open(path, "r") as f:
            captions.append(f.readline())
    return captions


def save_captions(df, caption_dir, captions_path):
    """Captions of every image of this experiment found in the pool. Rewritten on each run, so a
    CLIP run (all images) after a VQA run (misclassified only) extends the file."""
    images = [image for image in df['image'] if os.path.exists(caption_path_for(caption_dir, image))]
    pd.DataFrame({"image": images, "caption": read_captions(images, caption_dir)}).to_csv(captions_path, index=False)
    print(f"Captions of {len(images)} images stored in \"{captions_path}\"")


# ---------------------------------------------------------------------------
# Step 4: keywords
# ---------------------------------------------------------------------------
def extract_keywords(df_wrong_class, keyword_extraction_model):
    """Keywords from the joined captions of one class's misclassified images."""
    captions = ' '.join(df_wrong_class['caption'].tolist())
    if keyword_extraction_model in GPT_MODELS:
        return extract_gpt_keywords(captions, model=keyword_extraction_model)
    if keyword_extraction_model == "yake":
        return extract_keyword(captions)
    raise ValueError(f"Unknown keyword extraction model: '{keyword_extraction_model}'")


def load_or_extract_keywords(keywords_path, df_wrong, class_names, keyword_extraction_model):
    """Keywords are extracted once per experiment and reused, which also keeps GPT keywords fixed across runs."""
    if os.path.exists(keywords_path):
        with open(keywords_path) as f:
            saved = json.load(f)
        print("Keywords \"{}\" loaded".format(keywords_path))
        return {c: saved[class_names[c]] for c in (0, 1)}

    keywords = {c: extract_keywords(df_wrong[c], keyword_extraction_model) for c in (0, 1)}
    empty = [class_names[c] for c in (0, 1) if not keywords[c]]
    if empty:
        # extract_gpt_keywords returns [] when it can't parse the answer; caching that would break every later run.
        print(f"WARNING: no keywords for {empty}. Not storing them, the next run extracts them again.")
    else:
        with open(keywords_path, 'w') as f:
            json.dump({class_names[c]: keywords[c] for c in (0, 1)}, f, indent=2)
        print("Keywords stored in \"{}\"".format(keywords_path))
    return keywords


# ---------------------------------------------------------------------------
# Step 5: scores
# ---------------------------------------------------------------------------
def save_config(args, device, paths):
    config = {**vars(args), "device": str(device), "paths": paths}
    config_path = paths["run"] + "config.json"
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    print(f"Run directory: \"{paths['run']}\"")


def vqa_score(image_dir, df_correct, df_wrong, keywords, vqa_model, save_result, run_dir, api_workers=1):
    stats = {}
    for c in (0, 1):
        print(f"\nCalculate VQA score for class {c}")
        img_paths_correct = [image_dir + image for image in df_correct[c]['image'].to_list()]
        img_paths_wrong = [image_dir + image for image in df_wrong[c]['image'].to_list()]
        stats[c] = calculate_vqa_score(img_paths_correct, img_paths_wrong, keywords[c], model=vqa_model,
                                       workers=api_workers)

    if save_result:
        df_result = pd.DataFrame({
            'Metric': [
                'correct_ratios', 'wrong_ratios',
                'correct_keyword_occurrences', 'wrong_keyword_occurrences',
                'total_correct', 'total_wrong'
            ],
            'Class_0': list(stats[0]),
            'Class_1': list(stats[1]),
        })
        output_path = run_dir + 'vqa_scores.csv'
        df_result.to_csv(output_path, index=False)
        print(f"\nData saved to {output_path}")


def clip_score(args, image_dir, class_names, df_class, df_correct, df_wrong, keywords, run_dir):
    """CLIP score from the paper: similarity on wrong images minus similarity on correct ones."""
    if args.number_val_images is not None:
        print("Warning: If all images are classified correctly, then score calculation will throw an error")
    dist = {}
    for c in (0, 1):
        print(f"\nCLIP similarity for class '{class_names[c]}'")
        print(f"  wrong images ({len(df_wrong[c])}):")
        similarity_wrong = calc_similarity(image_dir, df_wrong[c]['image'], keywords[c])
        print(f"  correct images ({len(df_correct[c])}):")
        similarity_correct = calc_similarity(image_dir, df_correct[c]['image'], keywords[c])
        dist[c] = similarity_wrong - similarity_correct

    diffs = {}
    for c, other in ((0, 1), (1, 0)):
        print("\n" + "*"*60)
        print("Result for class :", class_names[c])
        print("*"*60 + "\n")
        diffs[c] = print_similarity(keywords[c], keywords[other], dist[c], dist[other], df_class[c])

    if args.save_result:
        print()
        for c in (0, 1):
            diff_path = run_dir + "diff_" + class_names[c] + ".csv"
            diffs[c].to_csv(diff_path)
            print(f"Data saved to {diff_path}")


if __name__ == "__main__":  #MR added this to prevent an error

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args = parse_args()
    print_config(args, device)
    confirm_config(args)

    paths = output_paths(args)
    caption_dir = paths["caption_pool"]

    print_step("STEP 1/5: Load dataset")
    val_dataset, class_names, image_dir = load_dataset(args)

    print_step("STEP 2/5: Classify images")
    df = load_or_classify(val_dataset, paths["predictions"], args.model, device)
    print_accuracy(df)

    print_step("STEP 3/5: Extract captions")
    # Keywords come from misclassified images only. The CLIP score also looks the keywords up
    # in the captions of the correctly classified images (Acc. column), VQA does not.
    needs_caption = df['correct'] == 0 if args.score == "vqa" else pd.Series(True, index=df.index)
    images_to_caption = df.loc[needs_caption, 'image'].tolist()
    print(f"Captions needed for {len(images_to_caption)} of {len(df)} images ({args.score.upper()} score)")
    check_caption_pool(caption_dir, args.captioning_model)
    usage.start_step("captioning", log_path=caption_dir + "usage.jsonl")
    extract_captions(images_to_caption, image_dir, caption_dir, args.captioning_model, args.api_workers)
    df.loc[needs_caption, 'caption'] = read_captions(images_to_caption, caption_dir)
    save_captions(df, caption_dir, paths["captions"])

    # Split into class 0 (landbird / not blond) and class 1 (waterbird / blond)
    df_class = {c: df[df['actual'] == c] for c in (0, 1)}
    df_correct = {c: df_class[c][df_class[c]['correct'] == 1] for c in (0, 1)}
    df_wrong = {c: df_class[c][df_class[c]['correct'] == 0] for c in (0, 1)}

    print_step("STEP 4/5: Extract keywords")
    usage.start_step("keywords", log_path=os.path.join(os.path.dirname(paths["keywords"]), "usage.jsonl"))
    keywords = load_or_extract_keywords(paths["keywords"], df_wrong, class_names, args.keyword_extraction_model)

    print_step(f"STEP 5/5: Calculate {args.score.upper()} score")
    if args.save_result:
        os.makedirs(paths["run"])
        save_config(args, device, paths)
    usage.start_step("vqa", log_path=paths["run"] + "usage.jsonl" if args.save_result else None)
    if args.score == "vqa":
        vqa_score(image_dir, df_correct, df_wrong, keywords, args.vqa_model, args.save_result, paths["run"],
                  args.api_workers)
    else:  # if not otherwise specified use CLIP score from paper
        clip_score(args, image_dir, class_names, df_class, df_correct, df_wrong, keywords, paths["run"])

    usage.print_summary()
    if args.save_result:
        usage.save_summary(paths["run"] + "usage.json")

    elapsed = int(time.perf_counter() - start_time)
    print(f"\nB2T finished in {elapsed // 3600}h {elapsed % 3600 // 60}m {elapsed % 60}s")
