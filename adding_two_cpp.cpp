#include <bits/stdc++.h>
// #include &lt;iostream&gt;
// #include &lt;chrono&gt;
// #include &lt;ctime&gt;

using namespace std;

int main(){
    vector<int> a;
    vector<int> b;
    
    int n = 1000;

    cout<<"Starting..."<<endl;
    using namespace std::chrono; 

    auto time1 = high_resolution_clock::now();

    for(int i=0;i<n;i++){
        a.push_back(i);
        b.push_back(i*2);
    }

    vector<int> c;
    for(int i=0;i<n;i++){
        c.push_back(a[i] + b[i]);
    }

    auto time2 = high_resolution_clock::now();

    auto duration = duration_cast<microseconds>(time2 - time1);
    cout << "Ending with..." << duration.count() << " millisecond(ms)"<< endl;
}