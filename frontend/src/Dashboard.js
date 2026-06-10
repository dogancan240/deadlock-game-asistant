import { useNavigate } from "react-router-dom";
import { useState } from "react";
import bg from "./construction.jpg"; // 📸 kendi resmini buraya koy

function Dashboard() {
  const navigate = useNavigate();
  const [openMenu, setOpenMenu] = useState(null);

  const contact = () => {
    window.location.href = "mailto:m.enesgunesel@outlook.com";
  };

  return (
    <div style={styles.container}>
      
      {/* NAVBAR */}
      <div style={styles.navbar}>
        <div style={styles.logo}>Turcy</div>

        <div style={styles.menu}>
          
          {/* ABOUT */}
            <div
            style={styles.dropdown}
            onClick={() =>
                setOpenMenu(openMenu === "about" ? null : "about")
            }
            >
            ABOUT US

            {openMenu === "about" && (
                <div style={styles.dropdownContent}>
                <div>Company(Soon)</div>
                <div>Team(Soon)</div>
                </div>
            )}
            </div>

            {/* WORK */}
            <div
            style={styles.dropdown}
            onClick={() =>
                setOpenMenu(openMenu === "work" ? null : "work")
            }
            >
            OUR WORK

            {openMenu === "work" && (
                <div style={styles.dropdownContent}>
                <div>Projects(Soon)</div>
                </div>
            )}
            </div>

            {/* NEWS */}
            <div
            style={styles.dropdown}
            onClick={() =>
                setOpenMenu(openMenu === "news" ? null : "news")
            }
            >
            NEWSROOM

            {openMenu === "news" && (
                <div style={styles.dropdownContent}>
                <div>Blog(Soon)</div>
                <div>Updates(Soon)</div>
                </div>
            )}
            </div>

            

        </div>

        <div style={styles.actions}>
          <button
            style={styles.logout}
            onClick={() => navigate("/", { replace: true })}
          >
            LOGOUT
          </button>
        </div>
      </div>

      {/* HERO */}
      <div style={styles.hero}>
        <div style={styles.overlay}></div>

        <div style={styles.content}>
          <h1 style={styles.title}>
            BUILDING YOUR <br /> VISION INTO REALITY.
          </h1>

          <button style={styles.button} onClick={contact}>
            CONTACT US
          </button>
        </div>
      </div>
    </div>
  );
}

const styles = {
  container: {
    height: "100vh",
    width: "100%",
    fontFamily: "Arial",
  },

  navbar: {
    position: "absolute",
    top: 0,
    width: "100%",
    display: "flex",
    justifyContent: "space-between",
    alignItems: "center", // 👈 EKLE
    padding: "15px 35px", // 👈 AZALT
    color: "white",
    zIndex: 2,
    background: "rgba(0,0,0,0.6)",
    backdropFilter: "blur(10px)",
  },

  logo: {
    fontSize: "24px",
  },

  menu: {
    display: "flex",
    gap: "30px",
    alignItems: "center",
  },

  dropdown: {
    position: "relative",
    cursor: "pointer",
    paddingBottom: "10px", // 👈 EKLE (çok kritik)
  },

  dropdownContent: {
    position: "absolute",
    top: "35px",
    background: "white",
    color: "black",
    padding: "10px",
    borderRadius: "6px",
    minWidth: "120px",
    boxShadow: "0 5px 15px rgba(0,0,0,0.2)",
    zIndex: 999,
  },

  actions: {
    display: "flex",
    gap: "10px",
    alignItems: "center",
    paddingRight: "30px", 
  },

  logout: {
    background: "#ff4d4f",
    border: "none",
    padding: "12px 12px",
    fontSize: "12px",
    color: "white",
    borderRadius: "6px",
    cursor: "pointer",
    marginRight: "20px",
  },

  contactTop: {
    color: "#f4b400",
    cursor: "pointer",
  },

  hero: {
    height: "100vh",
    backgroundImage: `url(${bg})`,
    backgroundSize: "cover",
    backgroundPosition: "center",
    position: "relative",
  },

  overlay: {
    position: "absolute",
    width: "100%",
    height: "100%",
    background: "rgba(0,0,0,0.5)",
  },

  content: {
    position: "relative",
    zIndex: 2,
    color: "white",
    top: "35%",
    left: "10%",
  },

  title: {
    fontSize: "60px",
    fontWeight: "bold",
    lineHeight: "1.2",
  },

  button: {
    marginTop: "20px",
    padding: "12px 25px",
    background: "white",
    border: "none",
    fontWeight: "bold",
    cursor: "pointer",
  },
};

export default Dashboard;