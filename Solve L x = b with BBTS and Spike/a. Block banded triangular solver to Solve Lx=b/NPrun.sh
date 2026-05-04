echo "Current running core number is: 1" 
g++ -fopenmp -g -w NonParBBTS.c mmio.c NonParmatcomput.c -o ./NPBBTS
./NPBBTS matrix.mtx vector.mtx x.mtx