import os, argparse, numpy as np, tensorflow as tf
from tensorflow.keras import layers, models

def build(img=180):
    model = models.Sequential([
        layers.Input((img,img,3)),
        layers.Conv2D(16,3,activation='relu'), layers.MaxPool2D(),
        layers.Conv2D(32,3,activation='relu'), layers.MaxPool2D(),
        layers.Conv2D(64,3,activation='relu'), layers.MaxPool2D(),
        layers.Flatten(), layers.Dense(64, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

def main(data_dir='./data/chest_xray', img=180, epochs=2):
    os.makedirs('models', exist_ok=True)
    if os.path.isdir(data_dir) and os.path.isdir(os.path.join(data_dir,'train')):
        ds_train = tf.keras.preprocessing.image_dataset_from_directory(os.path.join(data_dir,'train'),
                    image_size=(img,img), batch_size=32, label_mode='binary')
        ds_val = tf.keras.preprocessing.image_dataset_from_directory(os.path.join(data_dir,'val'),
                    image_size=(img,img), batch_size=32, label_mode='binary')
        model = build(img); model.fit(ds_train, validation_data=ds_val, epochs=epochs)
    else:
        model = build(img)
        x = np.random.rand(128, img, img, 3).astype('float32')
        y = np.random.randint(0,2,(128,1)); model.fit(x,y,epochs=2,verbose=2)
    model.save('models/cnn.keras'); print('Saved models/cnn.keras')

if __name__ == '__main__':
    main()
