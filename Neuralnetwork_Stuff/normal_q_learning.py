import os
import torch as T
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

class QNetwork(nn.Module):
    def __init__(self, learning_rate: float, savestate_file_name: str):
        super().__init__()
        self.savestate_dir: str = 'Savestates'
        self.savestate_file: str = os.path.join(self.savestate_dir, savestate_file_name)
        self.learning_rate: float = learning_rate
        #self.states:T.Tensor = None
        self.inputlayer: nn.Linear = nn.Linear(1176,2000)
        self.linearlayer2: nn.Linear = nn.Linear(2000,1000)
        self.linearlayer3: nn.Linear = nn.Linear(1000,512)
        self.output_layer: nn.Linear = nn.Linear(512, 184)



        self.optimizer: optim.Adam = optim.Adam(self.parameters(), lr=self.learning_rate)
        self.loss: nn.MSELoss = nn.MSELoss()
        if T.cuda.is_available():
            self.device: T.device = T.device('cuda:0')
        elif hasattr(T, 'xpu') and T.xpu.is_available():
            self.device: T.device = T.device('xpu:0')
        else:
            self.device: T.device = T.device('cpu')
        self.to(self.device)




    def forward(self, states: T.Tensor) -> T.Tensor:

        states = states.to(self.device)
        #here are the first 3 layers
        # die inputdaten(states(als tensor)) werden in die erste lineare schicht gegeben und die ergebnisse der gewichtug wird gespeichert
        input: T.Tensor = self.inputlayer(states)
        input = F.relu(input) # das ergebniss der gewichte wird durch die relu funktion gegeben und gespeichert.
        secondlayer: T.Tensor = self.linearlayer2(input)
        secondlayer = F.relu(secondlayer)
        thirdlayer: T.Tensor = self.linearlayer3(secondlayer)
        thirdlayer = F.relu(thirdlayer)
        output_layer: T.Tensor = self.output_layer(thirdlayer)

        return output_layer





    # i have to get back to this and unterstand how to save the model
    def save_savestate(self) -> None:
        print('... saving model ...')
        T.save(self.state_dict(), self.savestate_file)

    def load_savestate(self) -> None:
        print('... loading model ...')
        self.load_state_dict(T.load(self.savestate_file))