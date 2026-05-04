# path="/homes/deng106/hw/hw2a/"
g++ -fopenmp -g -w ParLayBBTS.cpp mmio.c ParLaymatcomput.cpp -o ./ParLayBBTS
./ParLayBBTS matrix.mtx vector.mtx x.mtx

