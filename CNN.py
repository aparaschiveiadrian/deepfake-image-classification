from sklearn.metrics import confusion_matrix, accuracy_score
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import random
import tensorflow as tf
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input, Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
)

#citire csv
train_csv = pd.read_csv("train.csv")
validation_csv = pd.read_csv("validation.csv")
test_csv = pd.read_csv("test.csv")

#path foldere de poze
TRAIN_DIR = "./train"
VALIDATION_DIR = "./validation"
TEST_DIR = "./test"

#train_csv.columns ['image_id', 'label']
train_imageId_ls = train_csv["image_id"].values
train_label_ls = train_csv["label"].values

validation_imageId_ls = validation_csv["image_id"].values
validation_label_ls = validation_csv["label"].values

test_imageId_ls = test_csv["image_id"].values

#functie pentru oglindire/rasturnare orizontala
def aug_flip(img_arr):
    img_flipped = np.fliplr(img_arr)
    return img_flipped
#functie pentru a roti imaginea cu un unghi foarte mic intre [-10.00, 10.00]
def aug_rotate(img_arr):
    angle = random.uniform(-10.0, 10.0)

    img = (img_arr * 255).astype(np.uint8)
    pil = Image.fromarray(img)
    rotated = pil.rotate(angle, resample=Image.BILINEAR)
    aug = np.asarray(rotated, dtype=np.float32) / 255.0
    return aug
#functie pentru extragerea valorilor RGB a pozelor
def get_image_rgb(id, dir):
    image_path = f"{dir}/{id}.png"
    img = Image.open(image_path).convert('RGB').resize((100,100))
    arr = np.array(img).astype(np.float32) / 255.0 
    return arr

def get_image_data(dir, ls):
    arr = []
    for i in range(len(ls)):
        print(f"IMAGINE :{i}, dir:{dir}")
        rgb_values = get_image_rgb(ls[i], dir)
        arr.append(rgb_values)
    np_arr = np.stack(arr)
    return np_arr

train_data = get_image_data(TRAIN_DIR, train_imageId_ls)
validation_data = get_image_data(VALIDATION_DIR, validation_imageId_ls)
test_data = get_image_data(TEST_DIR, test_imageId_ls)

cnt_categ = 5 # 0, 1 , 2, 3, 4
train_categ = to_categorical(train_label_ls, num_classes=cnt_categ)
val_categ = to_categorical(validation_label_ls, num_classes=cnt_categ)

#in training sunt 12500 de date, in plus 3750 o sa le flip-uim, iar inca 3750 le rotim
seed = 10#int(time.time())
cnt_aug = 3750
train_aug_flip_imgs = []
train_aug_flip_label = []

train_aug_rotate_imgs = []
train_aug_rotate_label = []
#selectam 3750 indecsi
#initial luasem 3750 indecsi pentru oglindire si inca un set random de 3750 indecsi pentru rotatii
#dar ca rezolvare finala, creez 2 copii a unui singur set de indecsi, carora aplic cele 2 metode de augmentare
#deoarece au fost obtinute rezultate mai bune asa, modelul invatand sa recunoasca mai eficient caracteristicile importante
aug_i = np.random.choice(len(train_data), size =cnt_aug, replace=False) #indecsi pentru augmentari
for i in aug_i:
    aug = aug_flip(train_data[i])
    train_aug_flip_imgs.append(aug)
    train_aug_flip_label.append(train_categ[i])

for i in aug_i:
    aug = aug_rotate(train_data[i])
    train_aug_rotate_imgs.append(aug)
    train_aug_rotate_label.append(train_categ[i])

train_img_final = np.concatenate([train_data, np.stack(train_aug_flip_imgs), np.stack(train_aug_rotate_imgs)])
train_label_final = np.concatenate([train_categ, np.stack(train_aug_flip_label), np.stack(train_aug_rotate_label)])

#GPU
#pe masura ce cresc numarul de filtre aplicate, cresc si rata de neuroni dezactivati pentru a evita supraantrenarea
with tf.device("/device:DML:0"):
    model = Sequential([
        #toate imaginile au aceasta dimensiune
        Input(shape=(100, 100, 3)),

        Conv2D(32, (3,3), activation='relu', padding='same'),
        BatchNormalization(),
        Conv2D(32, (3,3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(),
        Dropout(0.20),

        Conv2D(64, (3,3), activation='relu', padding='same'),
        BatchNormalization(),
        Conv2D(64, (3,3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(),
        Dropout(0.25),

        Conv2D(128, (3,3), activation='relu', padding='same'),
        BatchNormalization(),
        Conv2D(128, (3,3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(),
        Dropout(0.3),

        Flatten(),
        Dense(256, activation='relu'),
        BatchNormalization(),
        Dropout(0.4),
        Dense(cnt_categ, activation='softmax')
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    model.summary()

print("Starting training...")
history = model.fit(
    train_img_final, train_label_final,
    batch_size=32,
    epochs=40,
    shuffle=True
)

#confussion matrix
#facem predictia si comparam valorile obtinute cu cele expected
val_preds_prob = model.predict(validation_data)
val_preds = np.argmax(val_preds_prob, axis=1)
val_true = np.argmax(val_categ, axis=1)     
cm = confusion_matrix(val_true, val_preds)
acc = accuracy_score(val_true, val_preds)

class_names = ['0', '1', '2', '3', '4']
plt.figure(figsize=(9, 7))
plt.imshow(cm, cmap='Reds')
plt.title('Confusion Matrix pentru CNN pentru setul de validare', fontsize=16)
plt.colorbar()
tick_marks = np.arange(len(class_names))
plt.xticks(tick_marks, class_names, rotation=45, ha='right', fontsize=10)
plt.yticks(tick_marks, class_names, fontsize=10)
for i in range(len(cm)):
    for j in range(len(cm[i])):
        if cm[i, j] > cm.max() / 2:
            color = "yellow" 
        else:
            color = "red"
        plt.text(j, i, str(cm[i, j]), ha='center', va='center', color=color)
plt.xlabel('Clasa in urma predictiei', fontsize=16)
plt.ylabel('Clasa adevarata', fontsize=16)
plt.tight_layout()
cm_filename = "confusion_matrix_cnn.png"
plt.savefig(cm_filename, dpi=150) 
plt.close()


print(f"Acuratete validare: {acc:.4f}")

plt.figure(figsize=(9,7))
plt.subplot(1,2,1)
plt.plot(history.history['loss'], label='Loss')
plt.title('Evolutie Loss'); plt.legend()
plt.subplot(1,2,2)
plt.plot(history.history.get('accuracy', history.history.get('acc')), label='Acuratete')
plt.title('Evolutie acuratete'); plt.legend()
plt.tight_layout(); plt.savefig('training_aug.png')


predictie_test = model.predict(test_data)
#probabilitatea favorabila
pred_test_labels = np.argmax(predictie_test, axis=1)

submission = pd.DataFrame({
    'image_id': test_imageId_ls,
    'label': pred_test_labels
})
submission.to_csv('cnn_test.csv', index=False)
print("Predictie pentru test facuta.")
