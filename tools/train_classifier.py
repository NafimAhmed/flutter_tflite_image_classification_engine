"""Local training. Manifest CSV: path,label,group (capture session).
Install tensorflow, numpy, pillow, scikit-learn in a compatible Python venv.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf


def read_manifest(path):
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
                    im.convert("RGB").load()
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
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    tf.keras.utils.set_random_seed(args.seed)
    rows, skipped = read_manifest(args.manifest)
    (out/"filtration.json").write_text(json.dumps(skipped,indent=2))
    classes = sorted({r[1] for r in rows})
    if len(classes)<2:
        raise ValueError("At least two classes required")
    pool, test = split(rows,.30,args.seed)
    train, val = split(pool,.20,args.seed+1)
    splits = {"train":train,"validation":val,"test":test}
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
                    return np.asarray(im.convert("RGB"),dtype=np.uint8)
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
            callbacks=[
                tf.keras.callbacks.ModelCheckpoint(str(path),monitor="val_loss",save_best_only=True),
                tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss",factor=.5,patience=3,min_lr=1e-6),
                tf.keras.callbacks.EarlyStopping(monitor="val_loss",patience=10,restore_best_weights=True),
            ])
        (out/(name+"_history.json")).write_text(json.dumps(history.history,default=float))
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
    (out/"labels.txt").write_text("\n".join(classes)+"\n",encoding="utf-8")
    report_path=out/"report.json"
    report_path.write_text(json.dumps(result,indent=2))
    if passed:
        # Export candidate in memory; validate runtime metrics before writing.
        blob=tf.lite.TFLiteConverter.from_keras_model(best).convert()
        interpreter=tf.lite.Interpreter(model_content=blob)
        interpreter.allocate_tensors()
        inp=interpreter.get_input_details()[0]
        output=interpreter.get_output_details()[0]
        lite_pred=[]
        for images,_ in test_ds:
            for image in images.numpy():
                interpreter.set_tensor(inp["index"],image[None].astype(inp["dtype"]))
                interpreter.invoke()
                lite_pred.append(int(np.argmax(interpreter.get_tensor(output["index"]))))
        result["tflite_test"]=metrics(np.array(lite_pred))
        if acceptable(result["tflite_test"]):
            (out/"best_model.tflite").write_bytes(blob)
            result["exported"]=True
        report_path.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
