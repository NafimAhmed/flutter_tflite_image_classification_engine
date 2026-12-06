/// Rectangular Hungarian assignment. Null costs forbid an association.
library;

/// Maximizes valid match count first, then minimizes total finite cost.
/// Unmatched rows return null. Input rows must have equal length.
List<int?> minimumCostAssignment(List<List<double?>> costs) {
  final n = costs.length;
  if (n == 0) return [];
  final m = costs.first.length;
  double largest = 0;
  for (final row in costs) {
    if (row.length != m) throw ArgumentError('Ragged assignment matrix');
    for (final value in row) {
      if (value == null) continue;
      if (!value.isFinite || value < 0) throw ArgumentError('Invalid assignment cost');
      if (value > largest) largest = value;
    }
  }
  if (m == 0) return List<int?>.filled(n, null);
  // Normalize real costs to [0,1], so one extra unmatched row always
  // outweighs any possible difference in the sum of valid associations.
  final scale = largest > 0 ? largest : 1.0;
  final columns = m + n;
  final unmatched = n + 1.0;
  final forbidden = 2 * unmatched;
  double cost(int row, int col) {
    if (col > m) return unmatched;
    final value = costs[row - 1][col - 1];
    return value == null ? forbidden : value / scale;
  }

  final u = List<double>.filled(n+1, 0);
  final v = List<double>.filled(columns+1, 0);
  final p = List<int>.filled(columns+1, 0);
  final way = List<int>.filled(columns+1, 0);

  for (var i=1; i<=n; i++) {
    p[0]=i;
    var j0=0;
    final minv=List<double>.filled(columns+1, double.infinity);
    final used=List<bool>.filled(columns+1,false);
    do {
      used[j0]=true;
      final i0=p[j0];
      var delta=double.infinity;
      var j1=0;
      for (var j=1;j<=columns;j++) {
        if (used[j]) continue;
        final cur=cost(i0,j)-u[i0]-v[j];
        if (cur<minv[j]) { minv[j]=cur; way[j]=j0; }
        if (minv[j]<delta) {delta=minv[j];j1=j;}
      }
      for (var j=0;j<=columns;j++) {
        if (used[j]) {u[p[j]]+=delta;v[j]-=delta;}
        else {minv[j]-=delta;}
      }
      j0=j1;
    } while(p[j0]!=0);
    do {
      final j1=way[j0];
      p[j0]=p[j1];
      j0=j1;
    } while(j0!=0);
  }
  final result=List<int?>.filled(n,null);
  for(var j=1;j<=m;j++) {
    final row=p[j];
    if(row!=0 && costs[row-1][j-1]!=null) result[row-1]=j-1;
  }
  return result;
}
