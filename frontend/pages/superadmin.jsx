import { useState, useEffect } from "react";
import Image from "next/image";
import {
  GoldCard, GoldCardHeader, GoldTable, GoldTr, GoldTd,
  GoldButton, GoldDialogBase, CancelButton, InputField,
  AlertBox, DangerButton, DeleteInfoCard, UserAvatar, RoleBadge,
} from "@/components/ui/gold";
import {
  UserPlus, Trash2, RefreshCw, X, Check,
  AlertTriangle, Shield, Users, Pencil, KeyRound, User,
} from "lucide-react";
import { parseApiError } from "@/lib/parseError";

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000/api";
const GOLD     = "#C8972A";
const GOLD_L   = "#E8B84B";

// ── Superadmin login gate ─────────────────────────────────────────────────────
const SuperAdminLogin = ({ onAuth }) => {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError]       = useState("");
  const [loading, setLoading]   = useState(false);

  const handleLogin = async (e) => {
    e.preventDefault(); setError("");
    setLoading(true);
    try {
      const res = await fetch(`${API_BASE}/superadmin/login`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ username, password }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Invalid credentials");
      const role = data.role || (() => {
        try { return JSON.parse(atob(data.access_token.split(".")[1])).role || ""; } catch { return ""; }
      })();
      if (role.toLowerCase() !== "superadmin") throw new Error("Access denied. Superadmin only.");
      onAuth(data.access_token);
    } catch (err) { setError(err.message); }
    finally { setLoading(false); }
  };

  return (
    <div className="min-h-screen bg-[#0A0C0F] flex items-center justify-center">
      <div className="w-full max-w-[360px] mx-4">
        <div className="flex flex-col items-center gap-3 mb-8">
          <div className="relative w-[160px] h-[58px]">
            <Image src="/taraji-store.png" alt="Taraji Store" fill className="object-contain" />
          </div>
          <div className="flex items-center gap-2 text-[rgba(200,151,42,0.8)]">
            <Shield size={16} />
            <span className="text-[0.85rem] font-semibold tracking-widest uppercase">Superadmin Panel</span>
          </div>
        </div>
        <GoldCard className="p-6">
          <form onSubmit={handleLogin} className="flex flex-col gap-4">
            <InputField label="Username" value={username} onChange={e => setUsername(e.target.value)} placeholder="superadmin" />
            <InputField label="Password" type="password" value={password} onChange={e => setPassword(e.target.value)} placeholder="••••••••" />
            {error && <AlertBox type="error">{error}</AlertBox>}
            <GoldButton type="submit" disabled={loading} className="w-full justify-center">
              {loading ? "Authenticating..." : "Access Panel"}
            </GoldButton>
          </form>
        </GoldCard>
      </div>
    </div>
  );
};

// ── Shared edit dialog (admin + operator) ─────────────────────────────────────
const EditDialog = ({ open, onClose, target, onSave, error }) => {
  const [edit, setEdit] = useState({ name:"", email:"", newPassword:"", confirmPassword:"" });
  useEffect(() => {
    if (target) setEdit({ name: target.name || target.full_name || "", email: target.email || "", newPassword:"", confirmPassword:"" });
  }, [target]);

  return (
    <GoldDialogBase open={open} onClose={onClose} title={`Edit ${target?.username}`} titleIcon={<Pencil size={16} />}
      description={<>Updating <strong className="text-[rgba(240,237,232,0.7)]">{target?.username}</strong></>}
      footer={<><CancelButton onClick={onClose}><X size={14} /> Cancel</CancelButton><GoldButton onClick={() => onSave(edit)}><Check size={14} /> Save Changes</GoldButton></>}>
      <div className="flex flex-col gap-3.5 py-2">
        <InputField label="Full Name" value={edit.name} onChange={e => setEdit({...edit, name:e.target.value})} placeholder="Full name" />
        <InputField label="Email" type="email" value={edit.email} onChange={e => setEdit({...edit, email:e.target.value})} placeholder="Email address" />
        <div className="pt-3.5" style={{ borderTop:"1px solid rgba(200,151,42,.12)" }}>
          <p className="flex items-center gap-1.5 text-[0.72rem] text-[rgba(200,151,42,0.7)] uppercase tracking-[.06em] mb-2.5">
            <KeyRound size={13} /> Change Password
            <span className="text-[rgba(240,237,232,0.25)] font-normal normal-case tracking-normal"> — leave blank to keep current</span>
          </p>
          <div className="flex flex-col gap-3">
            <InputField label="New Password" type="password" value={edit.newPassword} onChange={e => setEdit({...edit, newPassword:e.target.value})} placeholder="New password" />
            <InputField label="Confirm Password" type="password" value={edit.confirmPassword} onChange={e => setEdit({...edit, confirmPassword:e.target.value})} placeholder="Confirm new password" />
          </div>
        </div>
        {error && <AlertBox type="error">{error}</AlertBox>}
      </div>
    </GoldDialogBase>
  );
};

// ── Admins tab ────────────────────────────────────────────────────────────────
const AdminsTab = ({ token }) => {
  const [admins, setAdmins]         = useState([]);
  const [loading, setLoading]       = useState(false);
  const [fetchError, setFetchError] = useState("");
  const [isAdding, setIsAdding]     = useState(false);
  const [isDeleting, setIsDeleting] = useState(false);
  const [isEditing, setIsEditing]   = useState(false);
  const [toDelete, setToDelete]     = useState(null);
  const [toEdit, setToEdit]         = useState(null);
  const [form, setForm]             = useState({ name:"", email:"", username:"", password:"" });
  const [error, setError]           = useState("");

  const h = () => ({ Authorization: `Bearer ${token}` });

  const fetchAdmins = async () => {
    setLoading(true); setFetchError("");
    try {
      const res  = await fetch(`${API_BASE}/superadmin/users`, { headers: h() });
      const data = await res.json();
      const all  = Array.isArray(data) ? data : data?.users || [];
      setAdmins(all.filter(u => u.role === "admin"));
    } catch (e) { setFetchError(e.message); }
    finally { setLoading(false); }
  };

  useEffect(() => { fetchAdmins(); }, []);

  const reset = () => { setIsAdding(false); setIsDeleting(false); setIsEditing(false); setToDelete(null); setToEdit(null); setForm({ name:"", email:"", username:"", password:"" }); setError(""); };

  const handleCreate = async () => {
    setError("");
    if (!form.username || !form.password) { setError("Username and password are required"); return; }
    try {
      const res = await fetch(`${API_BASE}/auth/register`, {
        method: "POST",
        headers: { "Content-Type": "application/json", ...h() },
        body: JSON.stringify({ ...form, role: "admin" }),
      });
      if (!res.ok) { const d = await res.json(); throw new Error(parseApiError(d)); }
      await fetchAdmins(); reset();
    } catch (err) { setError(err.message); }
  };

  const handleEdit = async (edit) => {
    setError("");
    if (edit.newPassword && edit.newPassword !== edit.confirmPassword) { setError("Passwords do not match"); return; }
    try {
      const payload = { name: edit.name, email: edit.email };
      if (edit.newPassword) payload.password = edit.newPassword;
      const res = await fetch(`${API_BASE}/superadmin/operators/${toEdit.username}`, {
        method: "PUT",
        headers: { "Content-Type": "application/json", ...h() },
        body: JSON.stringify(payload),
      });
      if (!res.ok) { const d = await res.json(); throw new Error(parseApiError(d)); }
      await fetchAdmins(); reset();
    } catch (err) { setError(err.message); }
  };

  const handleDelete = async () => {
    try {
      await fetch(`${API_BASE}/superadmin/admins/${toDelete.username}`, { method: "DELETE", headers: h() });
      await fetchAdmins(); reset();
    } catch {}
  };

  return (
    <>
      <div className="flex items-center justify-between mb-4">
        <span className="text-[0.75rem] text-[rgba(240,237,232,0.35)]">{admins.length} admin{admins.length !== 1 ? "s" : ""}</span>
        <GoldButton onClick={() => { setIsAdding(true); setError(""); }}>
          <UserPlus size={14} /> Add Admin
        </GoldButton>
      </div>

      {fetchError && <AlertBox type="error" className="mb-4">API Error: {fetchError}</AlertBox>}

      <GoldCard>
        <GoldTable headers={[{ label:"Admin" }, { label:"Email" }, { label:"Actions", align:"right" }]}>
          {admins.length === 0 ? (
            <tr><td colSpan={3} className="p-12 text-center text-[rgba(240,237,232,0.3)] text-[0.875rem]">No admins yet.</td></tr>
          ) : admins.map((admin, idx) => (
            <GoldTr key={admin.username} delay={0.05 + idx * 0.04}>
              <GoldTd>
                <div className="flex items-center gap-2.5">
                  <UserAvatar initial={admin.username.charAt(0).toUpperCase()} index={idx} />
                  <div>
                    <p className="font-semibold text-[rgba(240,237,232,0.9)] leading-tight">{admin.username}</p>
                    {(admin.full_name || admin.name) && <p className="text-[0.72rem] text-[rgba(240,237,232,0.35)] mt-px">{admin.full_name || admin.name}</p>}
                  </div>
                </div>
              </GoldTd>
              <GoldTd className="text-[rgba(240,237,232,0.5)]">{admin.email || "—"}</GoldTd>
              <GoldTd className="text-right">
                <div className="inline-flex gap-1.5">
                  <button onClick={() => { setToEdit(admin); setError(""); setIsEditing(true); }}
                    className="inline-flex items-center gap-1 px-2.5 py-[5px] rounded-[7px] text-[0.8rem] cursor-pointer transition-colors duration-150 text-[#E8B84B] hover:bg-[rgba(200,151,42,0.2)]"
                    style={{ background:"rgba(200,151,42,.1)", border:"1px solid rgba(200,151,42,.2)" }}>
                    <Pencil size={13} /> Edit
                  </button>
                  <button onClick={() => { setToDelete(admin); setIsDeleting(true); }}
                    className="inline-flex items-center gap-1 px-2.5 py-[5px] rounded-[7px] text-[0.8rem] cursor-pointer transition-colors duration-150 text-[#ff6b6b] hover:bg-[rgba(193,26,23,0.22)]"
                    style={{ background:"rgba(193,26,23,.12)", border:"1px solid rgba(193,26,23,.2)" }}>
                    <Trash2 size={13} /> Delete
                  </button>
                </div>
              </GoldTd>
            </GoldTr>
          ))}
        </GoldTable>
      </GoldCard>

      {/* Add Admin Dialog */}
      <GoldDialogBase open={isAdding} onClose={reset} title="Add New Admin" titleIcon={<Shield size={16} />}
        description="Create a new admin account."
        footer={<><CancelButton onClick={reset}><X size={14} /> Cancel</CancelButton><GoldButton onClick={handleCreate}><Check size={14} /> Create Admin</GoldButton></>}>
        <div className="flex flex-col gap-3.5 py-2">
          <InputField label="Full Name" value={form.name} onChange={e => setForm({...form,name:e.target.value})} placeholder="Full name" />
          <InputField label="Email" type="email" value={form.email} onChange={e => setForm({...form,email:e.target.value})} placeholder="admin@example.com" />
          <InputField label="Username" value={form.username} onChange={e => setForm({...form,username:e.target.value})} placeholder="admin_username" />
          <InputField label="Password" type="password" value={form.password} onChange={e => setForm({...form,password:e.target.value})} placeholder="••••••••" />
          {error && <AlertBox type="error">{error}</AlertBox>}
        </div>
      </GoldDialogBase>

      {/* Edit Dialog */}
      <EditDialog open={isEditing} onClose={reset} target={toEdit} onSave={handleEdit} error={error} />

      {/* Delete Dialog */}
      <GoldDialogBase open={isDeleting} onClose={reset} title="Delete Admin" titleIcon={<AlertTriangle size={18} />}
        titleColor="#ff6b6b" borderColor="rgba(193,26,23,.25)" description="This will permanently delete the admin account."
        footer={<><CancelButton onClick={reset}>Cancel</CancelButton><DangerButton onClick={handleDelete}><Trash2 size={14} /> Delete</DangerButton></>}>
        {toDelete && <DeleteInfoCard title={toDelete.username} subtitle={toDelete.email} />}
      </GoldDialogBase>
    </>
  );
};

// ── Operators tab ─────────────────────────────────────────────────────────────
const OperatorsTab = ({ token }) => {
  const [operators, setOperators]   = useState([]);
  const [loading, setLoading]       = useState(false);
  const [fetchError, setFetchError] = useState("");
  const [isAdding, setIsAdding]     = useState(false);
  const [isDeleting, setIsDeleting] = useState(false);
  const [isEditing, setIsEditing]   = useState(false);
  const [toDelete, setToDelete]     = useState(null);
  const [toEdit, setToEdit]         = useState(null);
  const [form, setForm]             = useState({ name:"", email:"", username:"", password:"" });
  const [error, setError]           = useState("");

  const h = () => ({ Authorization: `Bearer ${token}` });

  const fetchOperators = async () => {
    setLoading(true); setFetchError("");
    try {
      const res  = await fetch(`${API_BASE}/superadmin/users`, { headers: h() });
      const data = await res.json();
      const all  = Array.isArray(data) ? data : data?.users || [];
      setOperators(all.filter(u => u.role === "operator"));
    } catch (e) { setFetchError(e.message); }
    finally { setLoading(false); }
  };

  useEffect(() => { fetchOperators(); }, []);

  const reset = () => { setIsAdding(false); setIsDeleting(false); setIsEditing(false); setToDelete(null); setToEdit(null); setForm({ name:"", email:"", username:"", password:"" }); setError(""); };

  const handleCreate = async () => {
    setError("");
    if (!form.username || !form.password) { setError("Username and password are required"); return; }
    try {
      const res = await fetch(`${API_BASE}/superadmin/operators`, {
        method: "POST",
        headers: { "Content-Type": "application/json", ...h() },
        body: JSON.stringify({ ...form, role: "operator" }),
      });
      if (!res.ok) { const d = await res.json(); throw new Error(parseApiError(d)); }
      await fetchOperators(); reset();
    } catch (err) { setError(err.message); }
  };

  const handleEdit = async (edit) => {
    setError("");
    if (edit.newPassword && edit.newPassword !== edit.confirmPassword) { setError("Passwords do not match"); return; }
    try {
      const payload = { name: edit.name, email: edit.email };
      if (edit.newPassword) payload.password = edit.newPassword;
      const res = await fetch(`${API_BASE}/superadmin/operators/${toEdit.username}`, {
        method: "PUT",
        headers: { "Content-Type": "application/json", ...h() },
        body: JSON.stringify(payload),
      });
      if (!res.ok) { const d = await res.json(); throw new Error(parseApiError(d)); }
      await fetchOperators(); reset();
    } catch (err) { setError(err.message); }
  };

  const handleDelete = async () => {
    try {
      const res = await fetch(`${API_BASE}/superadmin/operators/${toDelete.username}`, { method: "DELETE", headers: h() });
      if (res.ok) { await fetchOperators(); reset(); }
    } catch {}
  };

  return (
    <>
      <div className="flex items-center justify-between mb-4">
        <span className="text-[0.75rem] text-[rgba(240,237,232,0.35)]">{operators.length} operator{operators.length !== 1 ? "s" : ""}</span>
        <GoldButton onClick={() => { setIsAdding(true); setError(""); }}>
          <UserPlus size={14} /> Add Operator
        </GoldButton>
      </div>

      {fetchError && <AlertBox type="error" className="mb-4">API Error: {fetchError}</AlertBox>}

      <GoldCard>
        <GoldTable headers={[{ label:"Operator" }, { label:"Email" }, { label:"Role" }, { label:"Actions", align:"right" }]}>
          {operators.length === 0 ? (
            <tr><td colSpan={4} className="p-12 text-center text-[rgba(240,237,232,0.3)] text-[0.875rem]">No operators yet.</td></tr>
          ) : operators.map((op, idx) => (
            <GoldTr key={op.username} delay={0.05 + idx * 0.04}>
              <GoldTd>
                <div className="flex items-center gap-2.5">
                  <UserAvatar icon={<User size={14} color="rgba(200,151,42,.6)" />} index={idx} />
                  <div>
                    <p className="font-semibold text-[rgba(240,237,232,0.9)] leading-tight">{op.username}</p>
                    {(op.full_name || op.name) && <p className="text-[0.72rem] text-[rgba(240,237,232,0.35)] mt-px">{op.full_name || op.name}</p>}
                  </div>
                </div>
              </GoldTd>
              <GoldTd className="text-[rgba(240,237,232,0.5)]">{op.email || "—"}</GoldTd>
              <GoldTd><RoleBadge role={op.role} /></GoldTd>
              <GoldTd className="text-right">
                <div className="inline-flex gap-1.5">
                  <button onClick={() => { setToEdit(op); setError(""); setIsEditing(true); }}
                    className="inline-flex items-center gap-1 px-2.5 py-[5px] rounded-[7px] text-[0.8rem] cursor-pointer transition-colors duration-150 text-[#E8B84B] hover:bg-[rgba(200,151,42,0.2)]"
                    style={{ background:"rgba(200,151,42,.1)", border:"1px solid rgba(200,151,42,.2)" }}>
                    <Pencil size={13} /> Edit
                  </button>
                  <button onClick={() => { setToDelete(op); setIsDeleting(true); }}
                    className="inline-flex items-center gap-1 px-2.5 py-[5px] rounded-[7px] text-[0.8rem] cursor-pointer transition-colors duration-150 text-[#ff6b6b] hover:bg-[rgba(193,26,23,0.22)]"
                    style={{ background:"rgba(193,26,23,.12)", border:"1px solid rgba(193,26,23,.2)" }}>
                    <Trash2 size={13} /> Delete
                  </button>
                </div>
              </GoldTd>
            </GoldTr>
          ))}
        </GoldTable>
      </GoldCard>

      {/* Add Operator Dialog */}
      <GoldDialogBase open={isAdding} onClose={reset} title="Add New Operator" titleIcon={<User size={16} />}
        description="Create a new operator account."
        footer={<><CancelButton onClick={reset}><X size={14} /> Cancel</CancelButton><GoldButton onClick={handleCreate}><Check size={14} /> Create Operator</GoldButton></>}>
        <div className="flex flex-col gap-3.5 py-2">
          <InputField label="Full Name" value={form.name} onChange={e => setForm({...form,name:e.target.value})} placeholder="Full name" />
          <InputField label="Email" type="email" value={form.email} onChange={e => setForm({...form,email:e.target.value})} placeholder="operator@example.com" />
          <InputField label="Username" value={form.username} onChange={e => setForm({...form,username:e.target.value})} placeholder="operator_username" />
          <InputField label="Password" type="password" value={form.password} onChange={e => setForm({...form,password:e.target.value})} placeholder="••••••••" />
          {error && <AlertBox type="error">{error}</AlertBox>}
        </div>
      </GoldDialogBase>

      {/* Edit Dialog */}
      <EditDialog open={isEditing} onClose={reset} target={toEdit} onSave={handleEdit} error={error} />

      {/* Delete Dialog */}
      <GoldDialogBase open={isDeleting} onClose={reset} title="Delete Operator" titleIcon={<AlertTriangle size={18} />}
        titleColor="#ff6b6b" borderColor="rgba(193,26,23,.25)" description="This will permanently delete the operator account."
        footer={<><CancelButton onClick={reset}>Cancel</CancelButton><DangerButton onClick={handleDelete}><Trash2 size={14} /> Delete</DangerButton></>}>
        {toDelete && <DeleteInfoCard title={toDelete.username} subtitle={toDelete.email} />}
      </GoldDialogBase>
    </>
  );
};

// ── Main superadmin panel ─────────────────────────────────────────────────────
const SuperAdminPanel = ({ token }) => {
  const [tab, setTab]       = useState("admins");
  const [loading, setLoading] = useState(false);

  const tabs = [
    { key: "admins",    label: "Admins",    icon: <Shield size={14} /> },
    { key: "operators", label: "Operators", icon: <Users size={14} />  },
  ];

  return (
    <div className="min-h-screen bg-[#0A0C0F] p-6">
      <div className="max-w-[960px] mx-auto">

        {/* Header */}
        <div className="flex items-center justify-between mb-6 animate-fade-slide-up">
          <div className="flex items-center gap-2">
            <Shield size={20} color={GOLD} />
            <h1 className="text-[1.4rem] font-extrabold text-[rgba(240,237,232,0.92)] tracking-tight">Superadmin Panel</h1>
          </div>
        </div>

        {/* Divider */}
        <div className="h-px mb-6" style={{ background:"linear-gradient(90deg,transparent,rgba(200,151,42,.35),transparent)" }} />

        {/* Tabs */}
        <div className="flex gap-1 mb-6" style={{ borderBottom:"1px solid rgba(200,151,42,0.15)" }}>
          {tabs.map(t => (
            <button key={t.key} onClick={() => setTab(t.key)}
              className="inline-flex items-center gap-1.5 px-4 py-2 text-[0.85rem] font-medium bg-transparent border-none cursor-pointer -mb-px transition-colors duration-150"
              style={{
                borderBottom: `2px solid ${tab === t.key ? GOLD : "transparent"}`,
                color: tab === t.key ? GOLD : "rgba(156,163,175,0.8)",
              }}>
              {t.icon}{t.label}
            </button>
          ))}
        </div>

        {/* Tab content */}
        {tab === "admins"    && <AdminsTab    token={token} />}
        {tab === "operators" && <OperatorsTab token={token} />}

      </div>
    </div>
  );
};

// ── Page entry ────────────────────────────────────────────────────────────────
const SuperAdminPage = () => {
  const [token, setToken]   = useState(null);
  const [mounted, setMounted] = useState(false);

  useEffect(() => { setMounted(true); }, []);
  if (!mounted) return null;

  if (!token) return <SuperAdminLogin onAuth={setToken} />;
  return <SuperAdminPanel token={token} />;
};

export default SuperAdminPage;
