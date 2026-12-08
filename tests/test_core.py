import numpy as np
from PIL import Image

from core.spike_encoder import encode
from core.snn_model import simulate_features
from core.simulator import simulate_neuron
from data.dataset_loader import load_data
from data.dataset_loader import load_mnist
from data.preprocessing import preprocess_custom_image
from evaluation.metrics import evaluate
from training.trainer import train_model
from core.inference import predict
from training.model_manager import save_model, load_model


def test_encoders_shapes_and_reproducibility():
    x=np.array([[0.,.5],[1.,.25]])
    for mode in ("Rate","Poisson","Latency"):
        a=encode(x,mode,seed=8,duration=.02,dt=.001)
        assert a.shape==(20,4)
        assert np.array_equal(a,encode(x,mode,seed=8,duration=.02,dt=.001))


def test_lif_alif_probe_traces_and_spikes():
    for model in ("LIF","ALIF"):
        result=simulate_neuron(model,current=1.8,duration=.08,dt=.001)
        assert len(result["time"])==80
        assert np.count_nonzero(result["spikes"])>0
        assert result["voltage"].shape==(80,)


def test_nengo_network_has_nonzero_population_spikes_and_probes():
    counts, trace=simulate_features(np.ones((28,28)),n_neurons=12,duration=.02,seed=19,capture=True)
    assert counts.shape==(12,)
    assert np.count_nonzero(trace["spikes"])>0
    assert trace["voltage"].shape==(20,12)
    assert trace["output_spikes"].shape==(20,10)


def test_actual_training_prediction_and_persistence(tmp_path):
    from sklearn.datasets import load_digits
    ds=load_digits(); ix=np.r_[np.flatnonzero(ds.target==0)[:3],np.flatnonzero(ds.target==1)[:3]]
    images=np.stack([np.asarray(Image.fromarray((im*255/16).astype("uint8")).resize((28,28)),dtype=np.float32)/255 for im in ds.images[ix]])
    model=train_model(images,ds.target[ix],n_neurons=12,duration=.02,dt=.001,seed=5)
    result=predict(model,images[0])
    assert result["prediction"] in (0,1)
    assert result["spikes"].shape==(20,12)
    path=save_model(model,tmp_path/"model.pkl")
    restored=load_model(path)
    assert predict(restored,images[0])["prediction"] in (0,1)


def test_metrics_and_offline_dataset():
    metrics=evaluate([0,1,1],[0,1,0])
    assert metrics["accuracy"]==2/3
    assert 0<=metrics["f1"]<=1
    a=load_data(9); b=load_data(9)
    assert a[0].shape[1:]==(8,8) and np.array_equal(a[0],b[0])


def test_local_mnist_cache_is_normalized(tmp_path):
    np.savez_compressed(tmp_path/"mnist.npz",x_train=np.array([[[0,255]]],dtype=np.uint8),
                        y_train=np.array([3],dtype=np.uint8),x_test=np.array([[[128]]],dtype=np.uint8),
                        y_test=np.array([4],dtype=np.uint8))
    x,y,xt,yt=load_mnist(data_home=tmp_path)
    assert np.allclose(x[0,0],[0,1]) and np.allclose(xt[0,0],[128/255])
    assert y.tolist()==[3] and yt.tolist()==[4]


def test_custom_image_preprocessing_inverts_paper_background():
    arr=np.full((28,28),255,dtype=np.uint8); arr[8:20,12:16]=0
    processed=preprocess_custom_image(Image.fromarray(arr),size=(28,28))
    assert processed.shape==(28,28)
    assert processed[10:18,13:15].mean()>processed[0].mean()
