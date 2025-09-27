import time
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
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

#functie pentru extragerea valorilor RGB a pozelor
#returneaza o lista de tupluri pentru poza [(R, G, B), ...]
def get_image_rgb(id, dir):
    image_path = f"{dir}/{id}.png"
    img = Image.open(image_path) #incarc poza
    rgb = list(img.getdata())
    return rgb

#pentru un folder si lista de id-uri, returneaza lista histogramelor pozelor din folderul respectiv
def get_image_data(dir, ls, bins = 16):
    #lista tuturor histogramelor a pozelor din folder, in ordinea (R,G,B) pentru fiecare poza
    histogram_ls = []
    for i in range(len(ls)):
        print(f"IMAGINE :{i}, dir:{dir}")
        rgb_ls = get_image_rgb(ls[i], dir)
        rgb_ls = np.array(rgb_ls) 
        #impart valorile RGB normalizate in 16 galeti egale, densitatea este False, deoarece toate imaginile au aceeasi dimensiune
        r_histogram, intervals = np.histogram(rgb_ls[:, 0], bins=bins, range=(0,255), density=False)
        g_histogram, intervals = np.histogram(rgb_ls[:, 1], bins=bins, range=(0,255), density=False)
        b_histogram, intervals = np.histogram(rgb_ls[:, 2], bins=bins, range=(0,255), density=False)
        histogram = np.concatenate([r_histogram, g_histogram, b_histogram])
        histogram_ls.append(histogram) # 16 x 3 =48 valori per imagine
    return np.stack(histogram_ls)
#obtin lista histogramelor pentru ./train, ./validation, ./test
train_histogram = get_image_data(TRAIN_DIR, train_imageId_ls)
validation_histogram = get_image_data(VALIDATION_DIR, validation_imageId_ls)
test_histogram = get_image_data(TEST_DIR, test_imageId_ls)

#dupa obtinerea histogramelor, pentru antrenare si o acuratete cat mai buna, trebuie sa aleg k optim
#am decis sa iau 80% din valori aleator de training (10000),pentru a le salva in model, iar restul de 20%, le tratez ca pe 'unknown'
#astfel modelul, stiind raspunsul corect, aflam care este cel mai bun k pentru acest caz si salvam restul training data
#daca am avea un seed random, ar fi fost o generalizare mai buna, dar printr-o valoare standard rezultatele sunt reproductibile si mai ok pentru a efectua un raport
seed = 10#int(time.time())
train_histogram_save, train_histogram_find_k, train_label_save, train_label_find_k = train_test_split(train_histogram, train_label_ls, test_size= 0.2, random_state=seed, stratify=train_label_ls)

best_accuracy = 0.0
best_k = None
scores = []

print("Se cauta cel mai bun k.")
for k in range(1, 31):
    knn = KNeighborsClassifier(n_neighbors=k, metric='euclidean')
    knn.fit(train_histogram_save, train_label_save)
    y_pred = knn.predict(train_histogram_find_k)
    acc = accuracy_score(train_label_find_k, y_pred)
    scores.append((k, acc))

    if acc > best_accuracy:
        best_accuracy = acc
        best_k = k

print(f"Cel mai bun k gasit: {best_k}, cu acuratete: {best_accuracy}")
for k, acc in scores:
    print(f"K={k}, acuratete={acc:.4f}")

knn = KNeighborsClassifier(n_neighbors=best_k, metric='euclidean')
knn.fit(train_histogram, train_label_ls)

#facem predictia pentru datele de validare si salvam confussion amtrixul
pred_val = knn.predict(validation_histogram)
acc = accuracy_score(validation_label_ls, pred_val)
class_names = ['0', '1', '2', '3', '4']
cm = confusion_matrix(validation_label_ls, pred_val)
plt.figure(figsize=(9, 7)) 
plt.imshow(cm, cmap='Reds')
plt.title(f'Confussion Matrix pentru cel mai bun k:{best_k}, pe setul de validate')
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
cm_filename = "confusion_matrix_bestk.png"
plt.savefig(cm_filename, dpi=150) 
plt.close()
print(f"Acuratete validare: {acc}")

#predictie pentru teste, salvate in response_knn.csv
pred_test = knn.predict(test_histogram)
submission_data = pd.DataFrame({"image_id": test_csv["image_id"], "label": pred_test})
submission_data.to_csv("response_knn.csv", index=False)

#Grafic de acurate pentru valorile lui k
df_scores = pd.DataFrame(scores, columns=['k', 'accuracy'])
df_scores.to_csv('knn_k_results.csv', index=False)

plt.figure(figsize=(8, 6))
plt.plot(df_scores['k'], df_scores['accuracy'], marker='o')
plt.title('Acuratete pentru k')
plt.xlabel('Cei mai apropiati k vecini')
plt.ylabel('Acuratete')
plt.grid(True)
plt.tight_layout()
plt.savefig('k_acc.png', dpi=150)
plt.close()
