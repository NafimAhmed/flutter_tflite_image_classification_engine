"""Local training. Manifest CSV: path,label,group (capture session).
Install tensorflow, numpy, pillow, scikit-learn in a compatible Python venv.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf


def read_manifest(path, min_sharpness=None):
    records, seen, skipped = [], {}, []
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            p = (path.parent / row["path"]).resolve()
            label, group = row["label"].strip(), row["group"].strip()
            if not label or not group:
                raise ValueError("Every image needs a label and capture group")
            try:
                with Image.open(p) as im:
                    im.verify()
                with Image.open(p) as im:
                    rgb = ImageOps.exif_transpose(im).convert("RGB")
                    rgb.load()
                    if min_sharpness is not None:
                        gray = np.asarray(rgb.convert("L").resize((128,128)), dtype=np.float32)
                        lap = gray[:-2,1:-1] + gray[2:,1:-1] + gray[1:-1,:-2] + gray[1:-1,2:] - 4*gray[1:-1,1:-1]
                        sharpness = float(lap.var())
                        if sharpness < min_sharpness:
                            skipped.append({"path": str(p), "reason": "below sharpness threshold", "sharpness": sharpness})
                            continue
                digest = hashlib.sha256(p.read_bytes()).hexdigest()
            except (OSError, ValueError) as exc:
                skipped.append({"path": str(p), "reason": str(exc)})
                continue
            if digest in seen:
                if seen[digest] != label:
                    raise ValueError(f"Conflicting labels for identical image: {p}")
                skipped.append({"path": str(p), "reason": "exact duplicate"})
                continue
            seen[digest] = label
            records.append((str(p), label, group))
    return records, skipped


def split(rows, fraction, seed):
    """Select group-disjoint split by class counts, not model predictions."""
    labels = sorted({r[1] for r in rows})
    y = np.array([r[1] for r in rows])
    groups = np.array([r[2] for r in rows])
    best = None
    for left, right in GroupShuffleSplit(n_splits=300, test_size=fraction,
                                          random_state=seed).split(y, y, groups):
        if set(y[left]) != set(labels) or set(y[right]) != set(labels):
            continue
        error = abs(len(right)/len(rows)-fraction)
        error += sum(abs(np.sum(y[right]==c)/np.sum(y==c)-fraction)
                     for c in labels)/len(labels)
        if best is None or error < best[0]:
            best = (error,left,right)
    if best is None:
        raise ValueError("Not enough independent capture groups per class")
    return ([rows[i] for i in best[1]], [rows[i] for i in best[2]])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=50, help="Maximum per phase")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-sharpness", type=float, default=None,
                        help="Optional calibrated Laplacian variance threshold on 128x128 grayscale")
    parser.add_argument("--class-balance", action="store_true", help="Inverse-frequency class weights on training only")
    parser.add_argument("--export", choices=["float32","float16","int8"], default="float32")
    parser.add_argument("--representative-count", type=int, default=200)
    parser.add_argument("--plots", action="store_true", help="Requires matplotlib; write PNG learning curves and confusion matrix")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    if args.representative_count < 1 or (args.min_sharpness is not None and (not np.isfinite(args.min_sharpness) or args.min_sharpness < 0)):
        parser.error("invalid representative count or sharpness threshold")
    if args.plots:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    tf.keras.utils.set_random_seed(args.seed)
    rows, skipped = read_manifest(args.manifest, args.min_sharpness)
    (out/"filtration.json").write_text(json.dumps(skipped,indent=2))
    classes = sorted({r[1] for r in rows})
    if any(c in {"accuracy", "macro avg", "weighted avg", "micro avg", "samples avg"} for c in classes):
        raise ValueError("Class name conflicts with classification report reserved keys")
    if len(classes)<2:
        raise ValueError("At least two classes required")
    pool, test = split(rows,.30,args.seed)
    train, val = split(pool,.20,args.seed+1)
    splits = {"train":train,"validation":val,"test":test}
    class_counts = {c: sum(r[1] == c for r in train) for c in classes}
    class_weight = ({i: len(train)/(len(classes)*class_counts[c]) for i,c in enumerate(classes)}
                    if args.class_balance else None)
    dataset_fingerprint = hashlib.sha256()
    for p, label, group in sorted(rows):
        digest = hashlib.sha256(Path(p).read_bytes()).hexdigest()
        dataset_fingerprint.update(json.dumps([digest,label,group],ensure_ascii=False).encode("utf-8")+b"\n")
    (out/"dataset.json").write_text(json.dumps({
        "sha256": dataset_fingerprint.hexdigest(), "class_counts": class_counts,
        "seed": args.seed, "class_weight": class_weight, "min_sharpness": args.min_sharpness,
        "export": args.export, "tensorflow": tf.__version__,
    }, indent=2), encoding="utf-8")
    with (out/"split.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f)
        writer.writerow(["split","path","label","group"])
        for name, records in splits.items():
            writer.writerows((name,*r) for r in records)

    def data(records, shuffle=False):
        paths = [r[0] for r in records]
        labels = [classes.index(r[1]) for r in records]
        ds = tf.data.Dataset.from_tensor_slices((paths,labels))
        if shuffle:
            ds = ds.shuffle(len(records),seed=args.seed)
        def load(path, label):
            def read(p):
                with Image.open(p.numpy().decode()) as im:
                    return np.asarray(ImageOps.exif_transpose(im).convert("RGB"),dtype=np.uint8)
            image = tf.py_function(read,[path],tf.uint8)
            image.set_shape([None,None,3])
            return tf.image.resize(image,(224,224)), label
        return ds.map(load,num_parallel_calls=tf.data.AUTOTUNE).batch(16).prefetch(tf.data.AUTOTUNE)
    train_ds, val_ds, test_ds = data(train,True), data(val), data(test)
    base = tf.keras.applications.MobileNetV3Small(
        input_shape=(224,224,3),include_top=False,weights="imagenet",
        include_preprocessing=True)
    base.trainable=False
    inputs=tf.keras.Input((224,224,3))
    x=tf.keras.Sequential([
        tf.keras.layers.RandomRotation(.5),
        tf.keras.layers.RandomTranslation(.08,.08),
        tf.keras.layers.RandomZoom(.08),
        tf.keras.layers.RandomContrast(.1),
    ])(inputs)
    x=base(x,training=False)
    x=tf.keras.layers.GlobalAveragePooling2D()(x)
    x=tf.keras.layers.Dropout(.3)(x)
    outputs=tf.keras.layers.Dense(len(classes),activation="softmax",
        kernel_regularizer=tf.keras.regularizers.l2(.0001))(x)
    model=tf.keras.Model(inputs,outputs)

    def fit(lr,name):
        model.compile(optimizer=tf.keras.optimizers.Adam(lr),
            loss="sparse_categorical_crossentropy",metrics=["accuracy"])
        path=out/(name+".keras")
        history=model.fit(train_ds,validation_data=val_ds,epochs=args.epochs,
            class_weight=class_weight,
            callbacks=[
                tf.keras.callbacks.ModelCheckpoint(str(path),monitor="val_loss",save_best_only=True),
                tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss",factor=.5,patience=3,min_lr=1e-6),
                tf.keras.callbacks.EarlyStopping(monitor="val_loss",patience=10,restore_best_weights=True),
            ])
        (out/(name+"_history.json")).write_text(json.dumps(history.history,default=float))
        if args.plots:
            for metric in ("accuracy","loss"):
                fig, ax = plt.subplots()
                ax.plot(history.history[metric], label="train")
                ax.plot(history.history["val_"+metric], label="validation")
                ax.set(xlabel="Epoch", ylabel=metric, title=f"{name} {metric}")
                ax.legend()
                fig.tight_layout()
                fig.savefig(out/(name+"_"+metric+".png"), dpi=150)
                plt.close(fig)
        return path

    phase1=fit(.001,"phase1")
    base.trainable=True
    for layer in base.layers[:-30]:
        layer.trainable=False
    for layer in base.layers:
        if isinstance(layer,tf.keras.layers.BatchNormalization):
            layer.trainable=False
    phase2=fit(.00001,"phase2")
    candidates=[tf.keras.models.load_model(p) for p in (phase1,phase2)]
    losses=[m.evaluate(val_ds,verbose=0)[0] for m in candidates]
    best=candidates[int(np.argmin(losses))]
    best.save(out/"best_model.keras")
    train_acc=float(best.evaluate(data(train),verbose=0)[1])
    val_acc=float(best.evaluate(val_ds,verbose=0)[1])
    truth=np.array([classes.index(r[1]) for r in test])
    predicted=best.predict(test_ds,verbose=0).argmax(axis=1)
    def metrics(pred):
        return classification_report(truth,pred,labels=list(range(len(classes))),
            target_names=classes,output_dict=True,zero_division=0)
    def acceptable(report):
        return (report["accuracy"]>=.95 and report["macro avg"]["f1-score"]>=.95
                and all(min(report[c]["precision"],report[c]["recall"])>=.95
                        for c in classes))
    report=metrics(predicted)
    gap=max(0.,train_acc-val_acc)
    passed=val_acc>=.95 and gap<=.03 and acceptable(report)
    result={"training_accuracy":train_acc,"validation_accuracy":val_acc,
            "gap":gap,"test":report,"confusion_matrix":confusion_matrix(truth,predicted,
              labels=list(range(len(classes)))).tolist(),
            "split_counts":{k:len(v) for k,v in splits.items()},
            "selected_phase":int(np.argmin(losses))+1,"keras_gate_passed":bool(passed),
            "exported":False}
    if args.plots:
        fig, ax = plt.subplots(figsize=(max(5,len(classes)),max(4,len(classes))))
        matrix = np.asarray(result["confusion_matrix"])
        ax.imshow(matrix, cmap="Blues")
        ax.set(xticks=range(len(classes)), yticks=range(len(classes)),
               xticklabels=classes, yticklabels=classes, xlabel="Predicted", ylabel="Actual")
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        for i,j in np.ndindex(matrix.shape):
            ax.text(j,i,str(matrix[i,j]),ha="center",va="center")
        fig.tight_layout()
        fig.savefig(out/"confusion_matrix.png",dpi=150)
        plt.close(fig)
    (out/"labels.txt").write_text("\n".join(classes)+"\n",encoding="utf-8")
    report_path=out/"report.json"
    report_path.write_text(json.dumps(result,indent=2))
    if passed:
        # Export candidate in memory; validate runtime metrics before writing.
        converter=tf.lite.TFLiteConverter.from_keras_model(best)
        if args.export == "float16":
            converter.optimizations=[tf.lite.Optimize.DEFAULT]
            converter.target_spec.supported_types=[tf.float16]
        elif args.export == "int8":
            converter.optimizations=[tf.lite.Optimize.DEFAULT]
            # Representative images from training ONLY; deterministic balanced sampling.
            per_class = {c: iter([r for r in train if r[1] == c]) for c in classes}
            selected=[]
            while len(selected)<args.representative_count:
                before=len(selected)
                for c in classes:
                    row=next(per_class[c],None)
                    if row is not None:
                        selected.append(row)
                    if len(selected)>=args.representative_count:
                        break
                if len(selected)==before:
                    break
            def representative():
                for images,_ in data(selected):
                    for image in images.numpy():
                        yield [image[None].astype(np.float32)]
            converter.representative_dataset=representative
            converter.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            converter.inference_input_type=tf.int8
            converter.inference_output_type=tf.int8
        blob=converter.convert()
        interpreter=tf.lite.Interpreter(model_content=blob)
        interpreter.allocate_tensors()
        inp=interpreter.get_input_details()[0]
        output=interpreter.get_output_details()[0]
        lite_pred=[]
        result["export_type"]=args.export
        result["model_bytes"]=len(blob)
        result["input_quantization"]={"dtype":str(inp["dtype"]), "scale":float(inp["quantization"][0]), "zero_point":int(inp["quantization"][1])}
        result["output_quantization"]={"dtype":str(output["dtype"]), "scale":float(output["quantization"][0]), "zero_point":int(output["quantization"][1])}
        for images,_ in test_ds:
            for image in images.numpy():
                value=image[None]
                if np.issubdtype(inp["dtype"],np.integer):
                    scale, zero=inp["quantization"]
                    if scale<=0: raise ValueError("Invalid input quantization scale")
                    limits=np.iinfo(inp["dtype"])
                    value=np.clip(np.rint(value/scale+zero),limits.min,limits.max)
                interpreter.set_tensor(inp["index"],value.astype(inp["dtype"]))
                interpreter.invoke()
                scores=interpreter.get_tensor(output["index"])
                if np.issubdtype(output["dtype"],np.integer):
                    scale,zero=output["quantization"]
                    if scale<=0: raise ValueError("Invalid output quantization scale")
                    scores=(scores.astype(np.float32)-zero)*scale
                lite_pred.append(int(np.argmax(scores)))
        result["tflite_test"]=metrics(np.array(lite_pred))
        if acceptable(result["tflite_test"]):
            (out/"best_model.tflite").write_bytes(blob)
            result["exported"]=True
        report_path.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
