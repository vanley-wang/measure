path = "X:\sambashare\Measure\test.mat";
load(path)

scatter3(t1x,t1y,t1z,'filled','blue')
hold on
scatter3(t2x,t2y,t2z,'filled','yellow')
hold on
scatter3(t3x,t3y,t3z,'filled','red')
hold on
scatter3(t4x,t4y,t4z,'filled','green')