# import torch
# import math
# import os
# import torch.nn as nn
# import torch.nn.functional as F
# import torch.optim as optim
# import numpy as np

# from scipy import ndimage, datasets
# from keras.datasets import mnist
import os
import math
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import matplotlib.widgets as button1
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

#from torchvision import datasets, transforms
#from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
#fig = plt.figure()
torch.manual_seed(67)

while True:
    try:
        mode=int(input("Mode?"))
        break
    except:
        pass
def main():
    plt.figure(2)
    plt.plot(xx,yy,linestyle='-', label='loss1', color='blue')
    #plt.plot(xx,yw,linestyle='-', label='w grad', color='red')
    #plt.plot(xx,yb,linestyle='-', label='b grad', color='green')

    plt.xlabel("Number of opt trial")
    plt.ylabel("Loss1")
    plt.title("test")
    plt.legend()
    plt.grid(True)
    if mode == 0:
        plt.figure(1)
    plt.show()
def psave(mlp00,filename):
    os.makedirs(os.path.join("parameter", filename), exist_ok=True)
    temp=""
    for ii, jj in mlp00.state_dict().items():
        temp01=""
        for a in jj.tolist():
            temp01+=f'{a},\n'
        temp+=f"{ii!r}: torch.tensor([\n{temp01}], dtype=torch.float32),\n"
    with open(f"parameter/{filename}/parameter.txt", "w") as file1:
        #file1.write(mlp2.parameters())
        file1.write(f"{{\n{temp}}}")
        pass
    torch.save(mlp00.state_dict(), f"parameter/{filename}/parameter.pth")
def pload(filename, mlp00):
        with open(f"parameter/{filename}/parameter.pth", "rb") as file01:#rb meen read binary
            mlp00.load_state_dict(torch.load(file01, weights_only=True))
def bitmap_nxn_generator(n, functionthatuseoutputtodosomething=None):
    grid = np.zeros((n, n), dtype=np.float32)
    fig, ax = plt.subplots()
    plt.subplots_adjust(top=0.67)
    img = ax.imshow(grid, cmap="gray", vmin=0, vmax=1)
    ax.set_title("1+1=3", pad=10)
    
    btn1_ax = fig.add_axes([0.1, 0.88, 0.30, 0.06])
    btn1 = button1.Button(ax=btn1_ax, label="ResetUrUglyDraw",color="#2b5c8f",hovercolor="#4682b4")
    
    sld_ax = fig.add_axes([0.25, 0.80, 0.50, 0.04])
    sld = button1.Slider(sld_ax, label="Thikcness", valmin=1, valmax=8, valinit=3.01)
    
    btn2init = fig.add_axes([0.6, 0.88, 0.3, 0.06])
    btn2=button1.Button(ax=btn2init, label="Submit", color="#FF0000", hovercolor="#00FF00")
    
    sld2_ax = fig.add_axes([0.25, 0.72, 0.50, 0.04])
    sld2 = button1.Slider(sld2_ax, label="Contrast", valmin=0, valmax=1, valinit=0.6)
    
    btn1.label.set_color("white")
    btn1.label.set_fontsize(5)
    btn1.label.set_fontweight("bold")
    
    btn2.label.set_color("white")
    btn1.label.set_fontsize(11)
    
    def paint(event):
        if event.inaxes != ax or event.xdata is None or event.ydata is None:
            return
        
        x, y = int(round(event.xdata)), int(round(event.ydata))
        r = sld.val/2 -1 
        x_min, x_max = max(0, x - r), min(28, x + r + 1)
        y_min, y_max = max(0, y - r), min(28, y + r + 1)
        #grid[y_min:y_max, x_min:x_max] = 1.0
        for i in range(round(y_min), round(y_max)):
            for j in range(round(x_min), round(x_max)):
                rr=((i - y)**2 + (j - x)**2)**0.5
                grid[i, j] = max((1+sld2.val-rr/(r+1))*sld2.val,min(1,r-1-rr)*1e9)+max(grid[i, j], 0)#min(1, (1+sld2.val**0.5) - rr/(r+1)))
                #grid[i, j] = max(sld2.val,min(1,r-0.3-rr)*1e9)#*max(grid[i, j], 1)#min(1, (1+sld2.val**0.5) - rr/(r+1)))
        img.set_data(grid)
        fig.canvas.draw_idle()
    modedraw = False
    def update1(val):
        ax.set_title(f"1+1= {int(val)}")
        fig.canvas.draw_idle()
    def on_click(event):
        #print("Current slider value:", sld.val)
        grid[:] = 0.0
        img.set_data(grid)
        fig.canvas.draw_idle()
    def on_press(event):
        nonlocal modedraw
        if event.inaxes == ax:
            modedraw = True
            paint(event)
    def on_move(event):
        if modedraw:
            paint(event)
    def on_release(event):
        nonlocal modedraw
        modedraw = False
    def on_submit(event):
        #bitmap1=[]
        data1=img.get_array().data.copy()
        #bitmap1.append(data1)
        if functionthatuseoutputtodosomething is not None:
            functionthatuseoutputtodosomething(data1)
    fig.canvas.mpl_connect("button_press_event", on_press)
    fig.canvas.mpl_connect("motion_notify_event", on_move)
    fig.canvas.mpl_connect("button_release_event", on_release)
    btn1.on_clicked(on_click)
    btn2.on_clicked(on_submit)
    sld.on_changed(update1)
    plt.show()

if mode==0:
    testx=[[1.],[3.],[5.],[7.],[9.]]
    testy=[[1.],[2.],[2.],[4.],[5.]]
    d1= torch.tensor(testx,dtype=torch.float32, requires_grad=False)
    d2= torch.tensor(testy,dtype=torch.float32, requires_grad=False)
    maxx=abs(d1).max().item()
    d1=d1/maxx
    x2=torch.cat([d1**5,d1**4,d1**3,d1**2,d1**1], dim=1)
    w=torch.tensor([[1.],[1.],[1.],[1.],[1.]], dtype=torch.float32, requires_grad=True)
    b=torch.tensor(0.,dtype=torch.float32,requires_grad=True)
    opt = torch.optim.SGD([w,b], lr=0.05)
    xx=[]
    yy=[]
    for i in range(1001):
        loss1=(x2@w+b-d2).pow(2).sum()
        loss1.backward()
        opt.step()
        opt.zero_grad()
        print(f"\n---{i} th---")
        print(f"Loss: {loss1.item():.10f}")
        xx.append(i)
        yy.append(float(f"{loss1.item():.10f}"))
    print("Expected function")
    fx=(f"{w[0][0]/(maxx**5)}x^5+{w[1][0]/(maxx**4)}x^4\n+{w[2][0]/(maxx**3)}x^3+{w[3][0]/(maxx**2)}x^2\n+{w[4][0]/maxx}x+{b}")
    print(fx)
    anyx = [xi/40 for xi in range(0,401)]
  
    print(anyx)
    f = lambda xj: (w[0][0].item()/(maxx**5))*xj**5+(w[1][0].item()/(maxx**4))*xj**4+(w[2][0].item()/(maxx**3))*xj**3+(w[3][0].item()/(maxx**2))*xj**2+(w[4][0].item()/maxx)*xj+b.item()
    fanyx= [f(aa) for aa in anyx]
    plt.figure(1)
    plt.plot(anyx, fanyx, label=f"")
    px=[testx[aaa1][0] for aaa1 in range(len(testx))]
    py =[testy[aaa2][0] for aaa2 in range(len(testy))]
    plt.scatter(px, py, color='red', zorder=100, label='test')
    plt.title(fx, fontsize=16, wrap=True, family='unifont')
    #plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    plt.grid(True)
    main()

if mode == 1:
    import pandas as pd
    import numpy as np
    np.random.seed(67)
    csvdata=pd.read_csv("ai_generated_data_to_test.csv")
    # print(list(csvdata.columns))
    # print(csvdata.iloc[:,[0,1,2,3,4,6]])
    presetdata=csvdata.iloc[:,[0,1,2,3,4]].values
    outputdata=csvdata.iloc[:,5].values.reshape(-1, 1)
    print(csvdata.iloc[:,5].values)
    print(presetdata)
    print(outputdata)
    # print(csvdata.values, "\n\n")
    # print(csvdata.iloc[1:3],"\n\n")
    # print(csvdata.iloc[1:3,0],"\n\n")
    # print(csvdata.iloc[1:3,1],"\n\n")
    # print(csvdata.iloc[2],"\n\n")
    # print(csvdata.iloc[0:2],"\n\n")
    # print(csvdata.iloc[1:5])
    #mlp1=nn.Sequential(nn.Linear(5,3200),nn.GELU(),nn.Linear(3200,16),nn.GELU(),nn.Linear(16,6),nn.GELU(),nn.Linear(6,1))
    mlp1=nn.Sequential(nn.Linear(5,16),nn.Linear(16,1))
    csvdatadata=torch.tensor(presetdata, dtype=torch.float32)/100
    csvdataoutput=torch.tensor(outputdata, dtype=torch.float32)/100
    optcsv1=torch.optim.Adam(mlp1.parameters(), lr=0.01)#, momentum=0.9)
    #print(csvdatadata)
    #print(csvdataoutput)
    for i in range(2001):
        losscsv1=(mlp1(csvdatadata)-csvdataoutput).pow(2).mean()
        losscsv1.backward()
        optcsv1.step()
        optcsv1.zero_grad()
        if i%200==0:
            print(f"{i} th, loss:{losscsv1}")
    inq="abcdef"
    while True:
        try:
            inq=[float(input(f"{k}?")) for k in ["STR", "AGI", "INT", "STA", "LUCK"]]
            inqtensor=torch.tensor(inq, dtype=torch.float32)/100
        except ValueError:
            print("passed")
            continue
        print(f"{mlp1(inqtensor).item()*100:.3f}")
    
    
if mode==2:
    import pandas as pd
    import numpy as np
    np.random.seed(67)
    train_data = datasets.MNIST(root='./data', train=True, download=True, transform=transforms.ToTensor())
    test_data= datasets.MNIST(root='./data', train=False, download=True, transform=transforms.ToTensor())
    img0=train_data.data.numpy()[3]
    img1=torch.tensor(train_data.data.numpy()[20856], dtype=torch.int32)
    #print(img1)
    #imgtemp = ndimage.binary_fill_holes(np.array([[1,0], [0, 1]]))
    img3= np.random.random((500,500))
    f1 = lambda x: (math.floor(2*x/8000)-2*math.floor(x/8000)) %255
    img4 = np.array([f1(i) for i in range(500*500)]).reshape(500,500)
    #img3withfilter = torchvision.transforms.functional.gaussian_blur(img3,kernel_size=(67,0))
    #img4withfilter =torchvision.transforms.functional.gaussian_blur(img4, kernel_size=0.1)
    #labeled_array, num_features = ndimage.label(img1)
    #labeled_array basically make any isolated 1 into acccending index order
    #--plt1=fig.add_subplot(221)
    #--plt2=fig.add_subplot(222)
    #plt3=fig.add_subplot(223)
    #plt4=fig.add_subplot(224)
    #--plt1.imshow(img0, cmap="grey")
    #plt2.imshow(img3withfilter)
    #--plt2.imshow(img1, cmap="grey")
    #plt4.imshow(datasets.ascent(), cmap="grey")
    sampledata, sampleanswer = train_data.data.numpy(), train_data.targets.numpy()
    chunk=DataLoader(train_data, batch_size=128,shuffle=True)
    #traintensor=torch.tensor(sampledata, dtype=torch.float32)/255
    #trainans=torch.tensor(sampleanswer, dtype=torch.long)
    mlp2=nn.Sequential(nn.Flatten(),nn.Linear(28*28, 128),nn.ReLU(), nn.Linear(128,64),nn.ReLU(),nn.Linear(64,10))#nn.Softmax(dim=1))
    try:
        if input("From file?(true) ")=="true":
            pload("digit", mlp2)
    except:
        print("failed")
        pass
            # mlp2.load_state_dict(torch.load("parameter/digitparameter1.pth"))
    # mlp2.eval()
    opt1=torch.optim.Adam((mlp2.parameters()), lr=0.0001)
    if input("Need train?(true) ")=="true":
        for i in range(50):
            for traintensor, trainans in chunk:
                #trainans_expand = F.one_hot(trainans, num_classes=10).float()
                loss2=nn.CrossEntropyLoss()(mlp2(traintensor), trainans)
                loss2.backward()
                opt1.step()
                opt1.zero_grad()
            if True:
                print(f"---{i} th---")
                print(loss2)
    else:
        print("didnyt trained")
    
    if input("saved:(true) ")=="true":
        
        psave(mlp2, "digit")
    else:
        print("didn't")
        #for ii, jj in mlp2.state_dict().items()
        # for ii, jj in mlp2.state_dict().items():
        #     for a in jj.tolist():
        #         temp01+=f'{a},\n'
        #     temp+=f"{ii!r}: torch.tensor([\n{temp01}\n], dtype=torch.float32),\n"
        # with open("parameter/digit/digitparameter1.txt", "w") as file1:
        #     #file1.write(mlp2.parameters())
        #     file1.write(f"{{\n{temp}}}")
        #     pass
        # torch.save(mlp2.state_dict(), "parameter/digit/digitparameter.pth")
    input1="247"
    mlp2.eval()
    def predict(data):
        fixedata=torch.tensor(data, dtype=torch.float32, requires_grad=False).reshape(1,-1)
        with torch.no_grad():
            print(f"Predict: {torch.argmax(mlp2(fixedata), dim=1).item()}")
        
    while True:
        try:
            intput1=int(input("no. of category(0-9999), go next step need type 0:"))
            if intput1==0:
                break
            chosenone=test_data.data.numpy()[intput1:intput1+1]
            plt.figure(1)
            plt.imshow(chosenone[0], cmap="grey")
            plt.axis("off")
            aaaa=(torch.tensor(chosenone, dtype=torch.float32)/255)
            with torch.no_grad():
                print(f"Predicted: {torch.argmax(mlp2(aaaa), dim=1).item()}, expected: {test_data.targets.numpy()[intput1]}")
            plt.show()
        except ValueError:
            print("qefwgernht")
        except IndexError:
            print("hfjtewrgty4rqv35 35y15 y3y5 13 gy5biequiu gv g4g4g4c1ug4cv iurgv grvui gr3")

    print(f"predicted: {bitmap_nxn_generator(28, predict)}")
if mode==3:
    xlist=[0.,1.,2.]
    ylist=[0.,2.,4.]
    xm=max(xlist)
    #xm=2*math.pi
    xlist=[x/xm for x in xlist]
    degree=2#even number
    widges=[1.]*(degree+1)
    def f(widges,x):
        temp=0#widges[0]
        for k in range(len(widges)):#1,len(widges),2):
            temp+=widges[k]*x**(len(widges)-k-1)
            #temp+=widges[k]*math.sin(((k-1)//2+1)*x)
            #temp+=widges[k+1]*math.cos(((k-1)//2+1)*x)
        return temp
    def loss1(widges, xlist, ylist):
        temp=0
        for x,y in zip(xlist,ylist):
           temp+=(f(widges,x)-y)**2
        temp=temp/len(xlist)
        # k=random.randint(0, len(xlist)-1)
        # temp+=(f(widges,x)-y)**2
        return temp
    def bpbetter(widges, xlist, ylist, ls=0.67):
        temp=[]
        h=1e-4
        for i in range(len(widges)):#_ in range(1000):#range(len(widges)):
            #i=random.randint(0,len(widges)-1)
            
            wh1=widges[:]
            wh2=widges[:]
            wh1[i]+=h
            wh2[i]-=h
            gradient=(loss1(wh1,xlist,ylist)-loss1(wh2,xlist,ylist))/(2*h)
            dgradient=(loss1(wh1,xlist,ylist)+loss1(wh2,xlist,ylist)-2*loss1(widges,xlist,ylist))
            print(dgradient)
            lsexp=(h**2)/dgradient
            temp.append(widges[i]-ls*gradient)
            #widges[i]=widges[i]-ls*gradient
        return temp#widges#temp
    #def ddf(widges, x):
        #h=1e-8
        #df= lambda x1: (loss1(widges,x1+h)-loss1(widges,x1-h)/(2*h))
        #return df(df(x))
    for i in range(2):
        if i%1==0:
            #print(f"---{i}th-{widges}--")
            pass
        
        widges=bpbetter(widges,xlist,ylist,0.1)
        
    print(f"finale equation (", end="")
    #print(f"f(x/2π)={widges[0]:.20f}+", end="")
    for i in range(len(widges)):#1,len(widges),2):
        temp=(i-1)//2+1
        #print(f"{widges[i]:.20f}sin({temp}*x)+{widges[i+1]:.20f}cos({temp}*x)+", end="")
        print(f"{widges[i]/(xm**(len(widges)-1-i)):.20f}x^{len(widges)-1-i}+", end="")
    print(")")
    for i in xlist:
        print(f"f({i*xm}, {f(widges,i)})")
if mode==4:
    import pandas as pd
    import numpy as np
    np.random.seed(67)
    csvdata=pd.read_csv("ai_generated_data_to_test.csv")
    X=csvdata.iloc[:,:5]
    Y=csvdata.iloc[:,5]
    print(X)
    print(X.to_numpy())
    XT=X.transpose()
    W=np.linalg.inv(XT@X)@(XT@Y)
    Wlist=W.tolist()
    def f1(w,x):
        temp=0
        for theta,x1 in zip(w,x):
            temp+=theta*x1
        return temp
    while True:
        try:
            input1=[float(input(f"{k}?")) for k in ["STR", "AGI", "INT", "STA", "LUCK"]]
        except ValueError:
            print("passed")
            continue
        print(f"{f1(Wlist,input1):.3f}")
    #XT(Xtheta-y)=0
    #theta=(XTX)^-1XTY
    #X(n*d)
    #theta=(d*1)
    
    
    
# if mode==1:
    
#     data1=torch.tensor([[0.,0.],[0.,1.],[1.,0.],[1.,1.]], dtype=torch.float32)
#     AND = torch.tensor([0.,0.,0.,1.])
#     XOR = torch.tensor([0.,1.,1.,0.])


#     print(data1, w)
#     print(data1@w)

#     #x1=torch.cat([d1,d1,d1,d1],dim=1)
#     #x2=torch.cat([d1**1,d1**2, d1**3, d1**4], dim=1)

#     #print(x2)

#     w=torch.tensor([1.,0.], dtype=torch.float32, requires_grad=True)
#     #w1=torch.tensor(-1., dtype=torch.float32, requires_grad=True)
#     b=torch.tensor(0., dtype=torch.float32, requires_grad=True)
#     #b1=torch.tensor(5., dtype=torch.float32, requires_grad=True)
#     print(data1, w)
#     print(data1@w)
#     xx=[]
#     yy=[]
#     yw=[]
#     yb=[]
#     mlp=nn.Sequential(nn.Linear(5,10),nn.ReLU(),nn.Linear(10,1))
#     #mlp.parameters()
#     opt = torch.optim.AdamW([w,b], lr=0.05)
#     for i in range(1001):
#         #loss1=(torch.matmul(x2,w)+b-d2).pow(2).sum()
#         #loss1=(data1@w+b-d2).pow(2).sum()
#         loss1 = F.binary_cross_entropy_with_logits(data1@w+b, AND)
#         loss1.backward()
#         #print(f"權重梯度: {w.grad}")
#         #print(f"偏置梯度: {b.grad}")
#         #yw.append(w.grad)
#         #yb.append(b.grad)
#         opt.step()
#         opt.zero_grad()
#         print(f"\n--- 第 {i} 輪訓練後 ---")
#         print(f"當前錯誤率 (Loss): {loss1.item():.10f}")
#         xx.append(i)
#         yy.append(float(f"{loss1.item():.10f}"))
    #print(f"{ b.item()}+{w[0][0].item()/maxx}*x+{w[1][0].item()/(maxx**2)}*x^2+{w[2][0].item()/(maxx**3)}*x^3+{w[3][0].item()/(maxx**4)}*x^4")
    
    #print(opt)
    #print(d1)
    
    
#     mlp3=nn.Sequential(nn.Flatten(),nn.Linear(3,6),nn.ReLU(), nn.Linear(6,1))
#     print(list(mlp3.parameters()))
#     print(list(mlp3.named_parameters()))
#     print(mlp3.state_dict())
#     [Parameter containing:
# tensor([[ 0.4558,  0.0658, -0.2065],
#         [ 0.2080,  0.2225,  0.3956],
#         [ 0.0473,  0.0480,  0.5398],
#         [-0.0817, -0.0514,  0.1209],
#         [-0.1857,  0.2277,  0.3848],
#         [ 0.3650, -0.5643, -0.4809]], requires_grad=True), Parameter containing:
# tensor([ 0.2008,  0.3387,  0.3787,  0.1830, -0.5254,  0.2018],
#        requires_grad=True), Parameter containing:
# tensor([[-0.2503,  0.0989,  0.2125,  0.3540, -0.3210,  0.1858]],
#        requires_grad=True), Parameter containing:
# tensor([0.3728], requires_grad=True)]


# [('1.weight', Parameter containing:
# tensor([[ 0.4558,  0.0658, -0.2065],
#         [ 0.2080,  0.2225,  0.3956],
#         [ 0.0473,  0.0480,  0.5398],
#         [-0.0817, -0.0514,  0.1209],
#         [-0.1857,  0.2277,  0.3848],
#         [ 0.3650, -0.5643, -0.4809]], requires_grad=True)), ('1.bias', Parameter containing:
# tensor([ 0.2008,  0.3387,  0.3787,  0.1830, -0.5254,  0.2018],
#        requires_grad=True)), ('3.weight', Parameter containing:
# tensor([[-0.2503,  0.0989,  0.2125,  0.3540, -0.3210,  0.1858]],
#        requires_grad=True)), ('3.bias', Parameter containing:
# tensor([0.3728], requires_grad=True))]


# OrderedDict([('1.weight', tensor([[ 0.4558,  0.0658, -0.2065],
#         [ 0.2080,  0.2225,  0.3956],
#         [ 0.0473,  0.0480,  0.5398],
#         [-0.0817, -0.0514,  0.1209],
#         [-0.1857,  0.2277,  0.3848],
#         [ 0.3650, -0.5643, -0.48m09]])), ('1.bias', tensor([ 0.2008,  0.3387,  0.3787,  0.1830, -0.5254,  0.2018])), ('3.weight', tensor([[-0.2503,  0.0989,  0.2125,  0.3540, -0.3210,  0.1858]])), ('3.bias', tensor([0.3728]))])