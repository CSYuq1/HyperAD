# Parse single-threaded strace -T logs and report nearest-rank percentiles in microseconds.
BEGIN { OFS=","; print "phase,replay,syscall,latency_us,error" > calls }
function fail() { bad=1; print "Invalid trace at line " NR > "/dev/stderr"; exit 1 }
/^write\(2, "ERX_SCORE_BEGIN\\n", 16\) += 16 / { if (active) fail(); active=1; round++; next }
/^write\(2, "ERX_SCORE_END\\n", 14\) += 14 / { if (!active) fail(); active=0; next }
/^--- |^\+\+\+ |^exit(_group)?\(/ { next }
{
    if (!match($0,/^([[:alnum:]_]+)\(.*\) += (.*) <([0-9]+\.[0-9]+)>$/,a)) fail()
    phase=active ? "scoring" : "outside"
    key=phase "," a[1]
    us=a[3]*1e6
    error=(a[2] ~ /^-1 /)
    print phase,(active ? round : ""),a[1],sprintf("%.3f",us),error > calls
    values[key][++count[key]]=us
    sum[key]+=us
    errors[key]+=error
    scored+=active
}
END {
    if (bad || active || round!=repeats) { print "Incomplete scoring windows" > "/dev/stderr"; exit 1 }
    if (!scored) print scene,dim,"scoring","NONE",0,0,0,"","","","",""
    PROCINFO["sorted_in"]="@ind_str_asc"
    for (key in count) {
        n=asort(values[key],sorted,"@val_num_asc")
        printf "%s,%s,%s,%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n",scene,dim,key,n,errors[key],sum[key],sum[key]/n,sorted[int((50*n+99)/100)],sorted[int((95*n+99)/100)],sorted[int((99*n+99)/100)],sorted[n]
    }
    print scene " D" dim ": " (scored+0) " scoring syscalls over " round " replays" > "/dev/stderr"
}
