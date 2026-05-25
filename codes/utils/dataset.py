import copy
import json
import os
import random
from urllib.parse import unquote

import pytorch_lightning as pl
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import CLIPProcessor


os.environ["TOKENIZERS_PARALLELISM"] = "false"


def _load_json_file(filepath):
    data = []
    if isinstance(filepath, str):
        with open(filepath, "r", encoding="utf-8") as f:
            data.extend(json.load(f))
    elif isinstance(filepath, list):
        for path in filepath:
            with open(path, "r", encoding="utf-8") as f:
                data.extend(json.load(f))
    return data


class DataModuleForBackbone(pl.LightningDataModule):
    def __init__(self, args):
        super(DataModuleForBackbone, self).__init__()
        self.args = args

        processor = CLIPProcessor.from_pretrained("model/clip-vit-base-patch32")
        self.tokenizer = processor.tokenizer
        self.image_processor = processor.feature_extractor

        with open(self.args.data.qid2id, "r", encoding="utf-8") as f:
            self.qid2id = json.loads(f.readline())

        self.raw_kb_entity = sorted(
            _load_json_file(self.args.data.entity), key=lambda x: x["id"]
        )
        self.kb_entity = self.setup_dataset_for_entity(self.raw_kb_entity)
        self.kb_id2entity = {
            raw_ent["id"]: ent
            for raw_ent, ent in zip(self.raw_kb_entity, self.kb_entity)
        }

        train_data = _load_json_file(self.args.data.train_file)
        self.train_data = self.setup_dataset_for_mention(train_data)
        self.val_data = self.setup_dataset_for_mention(
            _load_json_file(self.args.data.dev_file)
        )
        self.test_data = self.setup_dataset_for_mention(
            _load_json_file(self.args.data.test_file)
        )

    def setup_dataset_for_entity(self, data):
        input_data = []
        for sample_dict in tqdm(data, desc="PreProcessing"):
            sample_type = sample_dict["type"]
            if sample_type == "entity":
                entity = unquote(sample_dict.pop("entity_name"))
                attr = sample_dict.pop("attr")
                input_text = entity + " [SEP] " + attr
                input_dict = self.tokenizer(
                    input_text,
                    padding="max_length",
                    max_length=self.args.data.text_max_length,
                    truncation=True,
                )

            input_dict["img_list"] = sample_dict["image_list"]
            input_dict["sample_type"] = 0 if sample_type == "entity" else 1
            if "answer" in sample_dict.keys():
                input_dict["answer"] = self.qid2id[sample_dict["answer"]]
            input_data.append(input_dict)
        return input_data

    def setup_dataset_for_mention(self, data):
        input_data = []
        for sample_dict in tqdm(data, desc="PreProcessing"):
            sample_type = 1
            mention = unquote(sample_dict.pop("mentions"))
            text = sample_dict.pop("sentence")
            input_text = mention + " [SEP] " + text
            input_dict = self.tokenizer(
                input_text,
                padding="max_length",
                max_length=self.args.data.text_max_length,
                truncation=True,
            )
            input_dict["img_list"] = (
                [sample_dict["imgPath"]] if sample_dict["imgPath"] != "" else []
            )
            input_dict["sample_type"] = sample_type
            if "answer" in sample_dict.keys():
                input_dict["answer"] = self.qid2id[sample_dict["answer"]]
            if sample_dict["answer"] == "nil":
                continue
            input_data.append(input_dict)
        return input_data

    def choose_image(self, sample_type, img_list, is_eval=False):
        if len(img_list):
            img_name = img_list[0] if is_eval else random.choice(img_list)
            if sample_type == 1:
                img_name = img_name.split("/")[-1].split(".")[0] + ".jpg"
            try:
                img_path = os.path.join(
                    (
                        self.args.data.kb_img_folder
                        if sample_type == 0
                        else self.args.data.mention_img_folder
                    ),
                    img_name,
                )
                img = Image.open(img_path).resize((224, 224), Image.Resampling.LANCZOS)
                pixel_values = self.image_processor(img, return_tensors="pt")[
                    "pixel_values"
                ].squeeze()
            except Exception:
                print("Image processing failed:", img_path)
                pixel_values = torch.zeros((3, 224, 224))
        else:
            pixel_values = torch.zeros((3, 224, 224))
        return pixel_values

    def stack_tokenized_inputs(self, input_dict_list):
        if not input_dict_list:
            return {}
        input_dict = {}
        for key in input_dict_list[0].keys():
            input_dict[key] = torch.tensor(
                [sample[key] for sample in input_dict_list],
                dtype=torch.long,
            )
        return input_dict

    def train_collator(self, samples):
        img_list, sample_type, input_dict_list = [], [], []
        pixel_values, gt_ent_id = [], []

        for sample in samples:
            sample = dict(sample)
            img_list.append(sample.pop("img_list"))
            sample_type.append(sample.pop("sample_type"))
            input_dict_list.append(sample)
            gt_ent_id.append(sample.pop("answer"))

        for idx, _ in enumerate(input_dict_list):
            pixel_values.append(self.choose_image(sample_type[idx], img_list[idx]))

        input_dict = self.stack_tokenized_inputs(input_dict_list)
        input_dict["pixel_values"] = torch.stack(pixel_values)

        ent_info_list = [copy.deepcopy(self.kb_id2entity[idx]) for idx in gt_ent_id]
        ent_img_list, ent_type, ent_input_dict_list, ent_pixel_values = [], [], [], []
        for ent_dict in ent_info_list:
            ent_img_list.append(ent_dict.pop("img_list"))
            ent_type.append(ent_dict.pop("sample_type"))
            ent_input_dict_list.append(ent_dict)

        for idx, _ in enumerate(ent_input_dict_list):
            ent_pixel_values.append(self.choose_image(ent_type[idx], ent_img_list[idx]))

        ent_input_dict = self.stack_tokenized_inputs(ent_input_dict_list)
        ent_input_dict["pixel_values"] = torch.stack(ent_pixel_values)
        ent_input_dict["empty_img_flag"] = torch.tensor(
            [True if not len(_) else False for _ in ent_img_list],
            dtype=torch.bool,
        )

        for key, value in ent_input_dict.items():
            input_dict[f"ent_{key}"] = value
        return input_dict

    def eval_collator(self, samples):
        img_list, sample_type, input_dict_list = [], [], []
        pixel_values, gt_ent_id = [], []

        for sample in samples:
            sample = dict(sample)
            img_list.append(sample.pop("img_list"))
            sample_type.append(sample.pop("sample_type"))
            gt_ent_id.append(sample.pop("answer"))
            input_dict_list.append(sample)

        for idx, _ in enumerate(input_dict_list):
            pixel_values.append(
                self.choose_image(sample_type[idx], img_list[idx], is_eval=True)
            )

        input_dict = self.stack_tokenized_inputs(input_dict_list)
        input_dict["pixel_values"] = torch.stack(pixel_values)
        input_dict["answer"] = torch.tensor(gt_ent_id, dtype=torch.long)
        return input_dict

    def entity_collator(self, samples):
        pixel_values, img_list, sample_type, input_dict_list = [], [], [], []

        for sample in samples:
            sample = dict(sample)
            img_list.append(sample.pop("img_list"))
            sample_type.append(sample.pop("sample_type"))
            input_dict_list.append(sample)

        for idx, _ in enumerate(input_dict_list):
            pixel_values.append(
                self.choose_image(sample_type[idx], img_list[idx], is_eval=True)
            )

        input_dict = self.stack_tokenized_inputs(input_dict_list)
        input_dict["pixel_values"] = torch.stack(pixel_values)
        return input_dict

    def dataloader_kwargs(self):
        num_workers = int(self.args.data.num_workers)
        pin_memory = bool(
            getattr(self.args.data, "pin_memory", torch.cuda.is_available())
        )
        kwargs = {
            "num_workers": num_workers,
            "pin_memory": pin_memory,
        }
        if num_workers > 0 and bool(
            getattr(self.args.data, "persistent_workers", True)
        ):
            kwargs["persistent_workers"] = True
        return kwargs

    def entity_dataloader(self):
        return DataLoader(
            self.kb_entity,
            batch_size=self.args.data.embed_update_batch_size,
            shuffle=False,
            collate_fn=self.entity_collator,
            **self.dataloader_kwargs(),
        )

    def train_dataloader(self):
        return DataLoader(
            self.train_data,
            batch_size=self.args.data.batch_size,
            shuffle=True,
            collate_fn=self.train_collator,
            **self.dataloader_kwargs(),
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_data,
            batch_size=self.args.data.eval_batch_size,
            shuffle=False,
            collate_fn=self.eval_collator,
            **self.dataloader_kwargs(),
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_data,
            batch_size=self.args.data.eval_batch_size,
            shuffle=False,
            collate_fn=self.eval_collator,
            **self.dataloader_kwargs(),
        )
