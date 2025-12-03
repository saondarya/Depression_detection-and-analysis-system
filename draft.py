import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MutableDenseNDArray, MultiFeedForwardNetwork
imo
data = pd.read_csv('bwm_cars.csv')
X_train, X_test, y_train, y_test = train_test_split(data[['car_model', 'year', 'engine_size', 'fuel_type', 'mileage', 'price']], 
                                                   data['sold'], test_size=0.2)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
network = MultiFeedForwardNetwork(10, 50, activation='relu', solver='adam')
net = MutableDenseNDArray(shape=(1, X_train_scaled.shape[1]), format=np.float32)
net.copy_from(X_train_scaled)
with open('model.pkl', 'wb') as f:
    pickle.dump(net, f)
for i in range(50):
    net.reset()
    X_train_batch = scaler.transform([X_train[i * 100 : (i + 1) * 100]])
    y_train_batch = y_train[i * 100 : (i + 1) * 100]
    
    net.copy_from(X_train_batch)
    
    net.backward()
    
    t = float(i+1)/50
    if i > 0:
        error = np.mean((y_train_batch - (1 * t * net.dot(X_train_batch))).ravel())
        
        print('Epoch {}: Error={:.3f}'.format(i, error))
y_pred = net.predict(X_test_scaled)
accuracy = np.mean(y_pred == y_test)
print('Accuracy:', accuracy)