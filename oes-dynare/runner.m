% OES Dynare runner: solves model.mod in the current folder and writes result.json.
% Called by app.py as:  octave --no-gui --no-window-system -q runner.m
warning('off', 'all');            % hide package/toolbox notices in the web log
pkg load statistics;
addpath('/usr/lib/dynare/matlab');
out = struct('ok', false);
try
  warning('off', 'all');
  dynare model noclearall nograph nolog;
  names = cellstr(M_.endo_names);
  out.endo_names = names;
  out.exo_names  = cellstr(M_.exo_names);
  out.param_names = cellstr(M_.param_names);
  out.params = M_.params(:)';
  if isfield(oo_, 'steady_state'); out.steady_state = oo_.steady_state(:)'; end
  if isfield(oo_, 'dr') && isfield(oo_.dr, 'eigval')
    ev = oo_.dr.eigval(:);
    ev(~isfinite(ev)) = 1e300;           % JSON has no Inf
    out.eig_mod = abs(ev)';
    out.n_forward = M_.nsfwrd;
  end
  if isfield(oo_, 'irfs') && ~isempty(fieldnames(oo_.irfs))
    out.irfs = oo_.irfs;
  end
  if isfield(oo_, 'var') && ~isempty(oo_.var)
    out.var = oo_.var;
    if exist('var_list_', 'var') && ~isempty(var_list_)
      out.var_names = cellstr(var_list_);
    end
  end
  if isfield(oo_, 'mean') && ~isempty(oo_.mean); out.mean = oo_.mean(:)'; end
  if isfield(oo_, 'autocorr') && ~isempty(oo_.autocorr)
    ac = zeros(size(oo_.autocorr{1},1), numel(oo_.autocorr));
    for j = 1:numel(oo_.autocorr); ac(:,j) = diag(oo_.autocorr{j}); end
    out.autocorr = ac;
  end
  out.ok = true;
catch err
  out.ok = false;
  out.error = err.message;
end
fid = fopen('result.json', 'w');
fprintf(fid, '%s', jsonencode(out));
fclose(fid);
